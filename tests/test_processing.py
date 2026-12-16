"""Independent, tiny fixtures verify Stage 2 cleaning and deterministic transforms."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.database import initialize_database
from src.processing import DataProcessor, FLIGHT_COLUMNS, PREDICTION_FEATURES, delay_summary
from tests.test_database import raw_dir  # Reuse the unchanged Stage 1 temporary CSV fixture.


@pytest.fixture
def processor(raw_dir: Path, tmp_path: Path) -> DataProcessor:
    """Create an isolated SQLite snapshot containing seven source flights."""
    database = tmp_path / "source.sqlite3"
    initialize_database(raw_dir, database)
    return DataProcessor(database, tmp_path / "stage2", chunksize=2, min_route_flights=1)


@pytest.fixture
def joined(processor: DataProcessor) -> pd.DataFrame:
    """Get a single small weather-joined frame from the actual SQL implementation."""
    raw = pd.concat(list(processor.load_data()), ignore_index=True)
    return processor.correct_data_types(processor.merge_weather(raw))


def test_target_boundary_and_unknown_outcomes(processor: DataProcessor) -> None:
    """Exactly 15 and negative delays are class zero; unknown/excluded outcomes stay NA."""
    frame = pd.DataFrame({"arrival_delay": [-10, 15, 15.01, np.nan, 20, 30],
                          "cancelled": [0, 0, 0, 0, 1, 0], "diverted": [0, 0, 0, 0, 0, 1]})
    result = processor.create_target(frame)
    assert result.is_delayed.iloc[:3].tolist() == [0, 0, 1]
    assert result.is_delayed.iloc[3:].isna().all()
    assert str(result.is_delayed.dtype) == "Int8"
    assert "is_delayed" not in frame


def test_eligibility(processor: DataProcessor, joined: pd.DataFrame) -> None:
    """Cancelled, diverted and missing-target observations are excluded separately."""
    eligible = processor.filter_eligible_flights(joined)
    assert eligible.flight_id.tolist() == [1, 2, 5, 7]
    assert len(joined) == 7


def test_missing_and_impossible_measurements(processor: DataProcessor, joined: pd.DataFrame) -> None:
    """Unknown weather/distance stay unknown instead of being assigned a global median or zero."""
    joined.loc[0, "distance"] = 0
    joined.loc[0, "temperature_f"] = -500
    joined.loc[0, "wind_speed_knots"] = -1
    joined.loc[0, "precipitation_inches"] = -1
    joined.loc[0, "visibility_miles"] = -1
    result = processor.handle_missing_values(processor.handle_anomalies(joined))
    assert result.loc[0, ["distance", "temperature_f", "wind_speed_knots", "precipitation_inches", "visibility_miles"]].isna().all()
    assert result.loc[0, "distance_missing"]
    assert result.loc[0, "temperature_f_invalid"]
    assert len(result) == len(joined)
    featured = processor.engineer_features(result)
    assert pd.isna(featured.loc[0, "has_precipitation"])
    assert pd.isna(featured.loc[6, "has_precipitation"])


def test_duplicate_content_and_ambiguous_keys(processor: DataProcessor, joined: pd.DataFrame) -> None:
    """Remove identical content despite different IDs but preserve conflicting values under one key."""
    exact = joined.iloc[[0]].copy()
    exact["flight_id"] = 999
    conflict = joined.iloc[[0]].copy()
    conflict["flight_id"] = 1000
    conflict["arrival_delay"] = 17
    result = processor.remove_duplicates(pd.concat([joined, exact, conflict], ignore_index=True))
    assert len(result) == 8
    assert 999 not in result.flight_id.tolist()
    assert result.ambiguous_duplicate.sum() == 2
    assert result.loc[result.flight_number.eq(2)].shape[0] == 1


def test_same_flight_number_is_not_a_duplicate(processor: DataProcessor, joined: pd.DataFrame) -> None:
    """A reused flight number on another date is a distinct legitimate flight."""
    another_day = joined.iloc[[0]].copy()
    another_day["flight_id"] = 100
    another_day["flight_date"] += pd.Timedelta(days=1)
    result = processor.remove_duplicates(pd.concat([joined, another_day], ignore_index=True))
    assert len(result) == 8
    assert not result.ambiguous_duplicate.any()


def test_feature_boundaries_and_types(processor: DataProcessor, joined: pd.DataFrame) -> None:
    """Check documented distance bins, calendar conventions and precipitation missingness."""
    frame = processor.handle_missing_values(processor.handle_anomalies(joined))
    frame.loc[0:4, "distance"] = [500, 501, 1500, 1501, np.nan]
    result = processor.engineer_features(frame)
    assert result.distance_category.iloc[:4].tolist() == ["short", "medium", "medium", "long"]
    assert pd.isna(result.distance_category.iloc[4])
    assert result.day_of_week.eq(3).all()  # Thursday, 2015-01-01.
    assert result.month.eq(1).all()
    assert result.season.eq("winter").all()
    assert not result.is_weekend.any()
    assert result.time_of_day.eq("night").all()
    assert result.loc[0, "route"] == "LAX -> JFK"


def test_weather_merge_uses_prior_report_and_preserves_cardinality(processor: DataProcessor) -> None:
    """The prior Stage 1 observation is selected once; the future 08:11 report cannot match 08:10."""
    raw = pd.concat(list(processor.load_data()), ignore_index=True)
    result = processor.merge_weather(raw)
    assert len(result) == len(raw) and result.flight_id.is_unique
    assert result.loc[0, "observed_at_utc"] == pd.Timestamp("2015-01-01 08:06", tz="UTC")
    assert result.loc[0, "precipitation_inches"] == .01
    assert not result.loc[6, "weather_available"]
    with pytest.raises(ValueError, match="unique"):
        processor.merge_weather(pd.concat([raw, raw.iloc[[0]]]))
    with pytest.raises(ValueError, match="already"):
        processor.merge_weather(result)


@pytest.mark.parametrize("column,value,flag", [
    ("scheduled_hour", 24, "invalid_datetime"),
    ("flight_date", "bad-date", "invalid_datetime"),
    ("cancelled", 7, "invalid_status"),
    ("origin_airport", "BAD", "invalid_identifier"),
    ("flight_number", 1.5, "structural_invalid"),
])
def test_invalid_core_fields_are_flagged(processor: DataProcessor, column: str, value: object,
                                        flag: str) -> None:
    """Coercion and sanity checks do not silently create valid core data."""
    raw = pd.concat(list(processor.load_data()), ignore_index=True)
    raw[column] = raw[column].astype(object)
    raw.loc[0, column] = value
    typed = processor.correct_data_types(processor.merge_weather(raw))
    result = processor.handle_anomalies(typed)
    assert result.loc[0, flag]
    assert 1 not in processor.filter_eligible_flights(result).flight_id.tolist()


def test_negative_and_extreme_delays_are_preserved(processor: DataProcessor, joined: pd.DataFrame) -> None:
    """Delay outliers are diagnostic flags, not automatic deletion rules."""
    joined.loc[0, "arrival_delay"] = 1971
    checked = processor.handle_anomalies(joined)
    assert checked.loc[0, "extreme_arrival_delay"]
    assert checked.loc[6, "arrival_delay"] == -5
    assert len(processor.filter_eligible_flights(checked)) == 4


def test_numeric_identifiers_remain_separate(processor: DataProcessor, joined: pd.DataFrame) -> None:
    """No crosswalk is invented; unknown routes are absent from interpretable route rankings."""
    joined.loc[0, "origin_airport"] = "12892"
    checked = processor.handle_missing_values(processor.handle_anomalies(joined))
    result = processor.engineer_features(processor.create_target(processor.filter_eligible_flights(checked)))
    assert result.loc[0, "airport_identifier_unresolved"]
    assert result.loc[0, "numeric_airport_identifier"]
    assert pd.isna(result.loc[0, "route"])
    with pytest.raises(ValueError, match="identifiers"):
        processor.prediction_features(result)


def test_prediction_allowlist_excludes_outcomes_and_retrospective_weather(processor: DataProcessor,
                                                                         joined: pd.DataFrame) -> None:
    """Future model inputs cannot accidentally include targets, post-flight values or unverified weather."""
    checked = processor.handle_missing_values(processor.handle_anomalies(joined))
    frame = processor.engineer_features(processor.create_target(processor.filter_eligible_flights(checked)))
    inputs = processor.prediction_features(frame)
    assert list(inputs) == PREDICTION_FEATURES
    assert not set(inputs) & {"arrival_delay", "departure_delay", "is_delayed", "cancelled", "diverted", "temperature_f", "weather_available"}


def test_full_pipeline_audit_persistence_and_cache(processor: DataProcessor) -> None:
    """Reconcile every removal with persisted Parquet rows and exact Pandas EDA totals."""
    source_before = processor.database_path.read_bytes()
    tables = processor.process()
    assert processor.database_path.read_bytes() == source_before
    audit = tables["cleaning_audit"]
    assert audit.iloc[0].before_rows == 7
    assert audit.iloc[-1].after_rows == 4
    assert dict(zip(audit.stage, audit.removed_rows))["cancelled"] == 1
    assert dict(zip(audit.stage, audit.removed_rows))["diverted"] == 1
    assert dict(zip(audit.stage, audit.removed_rows))["unknown_target"] == 1
    assert tables["class_balance"].flight_count.tolist() == [3, 1]
    assert tables["delay_by_airline_code"].flight_count.sum() == 4
    assert tables["arrival_delay_histogram"].flight_count.sum() == 4
    assert tables["weather_coverage"].matched_flights.sum() == 3
    assert tables["weekday_hour_pivot"].loc[3, 0] == pytest.approx(100 / 3)
    clean = pd.read_parquet(processor.output_dir / "cleaned")
    assert len(clean) == clean.flight_id.nunique() == 4
    assert clean.is_delayed.eq(clean.arrival_delay.gt(15).astype("Int8")).all()
    cached = processor.process(reuse_existing=True)
    pd.testing.assert_frame_equal(tables["class_balance"], cached["class_balance"])


def test_duplicates_cross_raw_chunk_boundary(processor: DataProcessor, raw_dir: Path,
                                            tmp_path: Path) -> None:
    """Date-aligned streaming removes a confirmed duplicate even across nominal read blocks."""
    source = pd.read_csv(raw_dir / "flights.csv", dtype=str)
    pd.concat([source, source.iloc[[0]]], ignore_index=True).to_csv(raw_dir / "flights.csv", index=False)
    initialize_database(raw_dir, processor.database_path)
    tables = processor.process()
    audit = tables["cleaning_audit"].set_index("stage")
    assert audit.loc["duplicates", "removed_rows"] == 1
    assert audit.iloc[-1].after_rows == 4


def test_diagnosis_and_missing_schema(processor: DataProcessor, joined: pd.DataFrame) -> None:
    """Diagnostics expose missingness and substantive keys and reject incomplete schemas."""
    diagnostic = processor.diagnose_data(joined)
    assert diagnostic["quality"].set_index("column").loc["arrival_delay", "missing_count"] == 2
    assert dict(zip(diagnostic["overview"].metric, diagnostic["overview"].value))["rows"] == 7
    with pytest.raises(ValueError, match="Missing required columns"):
        processor.correct_data_types(joined.drop(columns="arrival_delay"))
    with pytest.raises(ValueError, match="empty"):
        processor.diagnose_data(joined.iloc[:0])
    with pytest.raises(FileNotFoundError):
        list(DataProcessor(Path("missing-database.sqlite3")).load_data())


def test_empty_delay_summary() -> None:
    """An absent weather subgroup yields an empty table rather than a fabricated zero rate."""
    empty = pd.DataFrame({"group": pd.Series(dtype="string"), "is_delayed": pd.Series(dtype="Int8"),
                          "arrival_delay": pd.Series(dtype="float64")})
    assert delay_summary(empty, "group").empty


def test_weekend_seasons_and_time_boundaries(processor: DataProcessor, joined: pd.DataFrame) -> None:
    """Check all four seasons and every transition between time-of-day bins."""
    frame = processor.handle_missing_values(processor.handle_anomalies(joined))
    frame["scheduled_hour"] = pd.Series([5, 6, 11, 12, 17, 18, 23], dtype="Int8")
    frame["flight_date"] = pd.to_datetime(["2015-01-03", "2015-04-04", "2015-07-04",
        "2015-10-03", "2015-12-06", "2015-01-05", "2015-01-05"])
    result = processor.engineer_features(frame)
    assert result.time_of_day.tolist() == ["night", "morning", "morning", "afternoon", "afternoon", "evening", "evening"]
    assert result.season.iloc[:4].tolist() == ["winter", "spring", "summer", "autumn"]
    assert result.is_weekend.tolist() == [True, True, True, True, True, False, False]


def test_unresolved_records_are_persisted_separately(processor: DataProcessor, raw_dir: Path) -> None:
    """Keep unresolved records in the eligible cohort and also save an explicit audit subset."""
    source = pd.read_csv(raw_dir / "flights.csv", dtype=str)
    source.loc[0, "ORIGIN_AIRPORT"] = "12892"
    source.to_csv(raw_dir / "flights.csv", index=False)
    initialize_database(raw_dir, processor.database_path)
    tables = processor.process()
    unresolved = pd.read_parquet(processor.output_dir / "unresolved_airports")
    assert len(unresolved) == 1
    assert unresolved.original_origin_airport.tolist() == ["12892"]
    assert tables["class_balance"].flight_count.sum() == 4
    assert tables["route_coverage"].identified_flights.sum() == 3
