"""Small fixtures verify report denominators, cause alignment and weather missingness."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.processing import DataProcessor, WEATHER_COLUMNS
from src.reporting import (DELAY_REASONS, delay_reason_tables, extended_eda_tables,
                           source_inventory, weather_categories)
from tests.test_database import raw_dir
from tests.test_processing import processor


def test_extended_summaries_use_eligible_cohort(processor: DataProcessor) -> None:
    """Airport counts cover eligible identified flights; weather counts exclude unmatched rows."""
    processor.process()
    tables = extended_eda_tables(processor)
    assert tables["delay_by_origin_airport"].flight_count.sum() == 4
    assert tables["delay_by_destination_airport"].delayed_flight_count.sum() == 1
    weather = tables["weather_comparisons"]
    pooled = weather.loc[weather.airport.eq("ALL matched airports")]
    assert pooled.groupby("weather_variable").flight_count.sum().tolist() == [3] * 4
    unknown = pooled.loc[pooled.weather_variable.eq("precipitation_inches") &
                         pooled.weather_category.eq("Unknown measurement")]
    assert unknown.flight_count.sum() == 1
    assert tables["weather_report_reuse"]["count"].tolist() == [3, 3]


def test_weather_category_boundaries_and_missingness() -> None:
    """Check fixed, documented cutoffs and distinguish unknown readings from good weather."""
    frame = pd.DataFrame({"precipitation_inches": [0, 0.0001, np.nan, 1],
        "visibility_miles": [2.99, 3, np.nan, 10], "temperature_f": [31.99, 32, np.nan, 86],
        "wind_speed_knots": [9.99, 10, np.nan, 20]})
    groups = weather_categories(frame)
    assert groups["precipitation_inches"].iloc[:2].tolist() == ["No precipitation (=0)", "Precipitation (>0)"]
    assert groups["visibility_miles"].iloc[:2].tolist() == ["Low (<3 mi)", "Normal proxy (>=3 mi)"]
    assert groups["temperature_f"].iloc[[0, 1, 3]].tolist() == ["Below freezing (<32 F)", "32 to <86 F", "Hot (>=86 F)"]
    assert groups["wind_speed_knots"].iloc[[0, 1, 3]].tolist() == ["<10 kt", "10 to <20 kt", ">=20 kt"]
    assert all(values.iloc[2] == "Unknown measurement" for values in groups.values())


def test_unresolved_airports_excluded_from_rankings(processor: DataProcessor) -> None:
    """Do not assign unresolved rows to fabricated airport names or IATA rankings."""
    processor.process()
    path = next((processor.output_dir / "cleaned").glob("*.parquet"))
    frame = pd.read_parquet(path)
    frame.loc[frame.flight_id.eq(1), "airport_identifier_unresolved"] = True
    frame.to_parquet(path, index=False)
    tables = extended_eda_tables(processor)
    assert tables["delay_by_origin_airport"].flight_count.sum() == 3
    assert tables["delay_by_destination_airport"].delayed_flight_count.sum() == 0


def test_source_inventory_is_read_only(processor: DataProcessor) -> None:
    """Read source dimensions and outcome counts without changing the SQLite bytes."""
    before = processor.database_path.read_bytes()
    tables = source_inventory(processor)
    assert tables["source_counts"].set_index("table").loc["flights", "row_count"] == 7
    assert tables["source_outcomes"].flight_count.sum() == 7
    assert len(tables["airport_names"]) == 2
    assert processor.database_path.read_bytes() == before


@pytest.fixture
def reasons_csv(processor: DataProcessor, raw_dir: Path) -> Path:
    """Add original omitted columns while keeping all ingested flight identities unchanged."""
    processor.process()
    path = raw_dir / "flights.csv"
    frame = pd.read_csv(path)
    for name in DELAY_REASONS:
        frame[name] = np.nan
    frame.loc[0, DELAY_REASONS] = [10, 0, np.nan, 6, 0]
    frame.loc[1, DELAY_REASONS] = [15, 0, 0, 0, 0]  # Exactly 15 is outside the project target.
    frame.loc[3, DELAY_REASONS] = [0, 0, 50, 0, 0]  # Diverted: outside the eligible cohort.
    frame.to_csv(path, index=False)
    return path


def test_reason_denominators_and_missing_values(processor: DataProcessor, reasons_csv: Path) -> None:
    """Causes describe delayed eligible arrivals; missing causes never enter means as zero."""
    tables = delay_reason_tables(processor, reasons_csv, chunksize=2)
    summary = tables["reason_summary"].set_index("reason")
    assert summary.eligible_delayed_flights.tolist() == [1] * 5
    assert summary.loc["AIR_SYSTEM_DELAY", "total_recorded_minutes"] == 10
    assert summary.loc["AIR_SYSTEM_DELAY", "share_of_recorded_minutes_pct"] == 62.5
    assert summary.loc["SECURITY_DELAY", "recorded_count"] == 1
    assert summary.loc["SECURITY_DELAY", "zero_count"] == 1
    assert summary.loc["AIRLINE_DELAY", "missing_count"] == 1
    assert pd.isna(summary.loc["AIRLINE_DELAY", "mean_recorded_minutes"])
    assert pd.isna(summary.loc["AIRLINE_DELAY", "total_recorded_minutes"])
    coverage = tables["reason_coverage"].set_index("source_cohort")
    assert coverage.flight_count.sum() == 7
    assert coverage.loc["Arrival delay =15 min", "any_reason_recorded"] == 1
    assert tables["reason_source_missingness"].set_index("reason").loc["AIRLINE_DELAY", "missing_count"] == 5


@pytest.mark.parametrize("change", ["reorder", "truncate", "outcome"])
def test_reason_source_alignment(processor: DataProcessor, reasons_csv: Path, change: str) -> None:
    """Reject a different raw snapshot instead of attaching causes to wrong flight IDs."""
    frame = pd.read_csv(reasons_csv)
    if change == "reorder":
        frame = frame.iloc[::-1]
    elif change == "truncate":
        frame = frame.iloc[:-1]
    else:
        frame.loc[0, "ARRIVAL_DELAY"] = 200
    frame.to_csv(reasons_csv, index=False)
    with pytest.raises(ValueError, match="differs from SQLite|align with SQLite"):
        delay_reason_tables(processor, reasons_csv, chunksize=2)


def test_absent_reason_columns_are_explicit(processor: DataProcessor, raw_dir: Path) -> None:
    """A source without optional causes is reported as unavailable, never invented."""
    tables = delay_reason_tables(processor, raw_dir / "flights.csv")
    assert not tables["reason_availability"].available_in_raw_csv.any()
    assert tables["reason_summary"].empty


def test_partial_reason_availability(processor: DataProcessor, reasons_csv: Path) -> None:
    """Summarize available cause columns and expose absent ones individually."""
    frame = pd.read_csv(reasons_csv).drop(columns="SECURITY_DELAY")
    frame.to_csv(reasons_csv, index=False)
    tables = delay_reason_tables(processor, reasons_csv, chunksize=2)
    assert len(tables["reason_summary"]) == 4
    availability = tables["reason_availability"].set_index("reason")
    assert not availability.loc["SECURITY_DELAY", "available_in_raw_csv"]


@pytest.mark.parametrize("value", [-1, np.inf])
def test_invalid_cause_minutes(processor: DataProcessor, reasons_csv: Path, value: float) -> None:
    """Reject corrupt recorded minutes rather than folding them into descriptive totals."""
    frame = pd.read_csv(reasons_csv)
    frame.loc[0, "AIR_SYSTEM_DELAY"] = value
    frame.to_csv(reasons_csv, index=False)
    with pytest.raises(ValueError, match="finite and nonnegative"):
        delay_reason_tables(processor, reasons_csv)
