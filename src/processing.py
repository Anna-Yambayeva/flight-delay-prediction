"""Auditable, chunked cleaning and descriptive EDA of the Stage 1 SQLite snapshot.

Weather is retrospective: the future prediction cutoff is 30 minutes before
scheduled departure, so unverified historical weather is excluded from the ML allowlist.
"""

import argparse
from collections.abc import Iterator
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from src.database import DEFAULT_DATABASE, PROJECT_ROOT, get_connection
from src.queries import WEATHER_JOIN

FLIGHT_COLUMNS = [
    "flight_id", "flight_date", "airline_code", "flight_number", "origin_airport",
    "destination_airport", "scheduled_departure", "scheduled_hour",
    "scheduled_departure_utc", "departure_delay", "arrival_delay", "cancelled",
    "diverted", "distance",
]
FLIGHT_KEY = ["flight_date", "airline_code", "flight_number", "origin_airport",
              "destination_airport", "scheduled_departure"]
WEATHER_COLUMNS = ["temperature_f", "wind_speed_knots", "precipitation_inches", "visibility_miles"]
PREDICTION_FEATURES = [
    "scheduled_hour", "day_of_week", "month", "is_weekend", "season", "time_of_day",
    "distance", "distance_missing", "distance_category", "airline_code",
    "origin_airport", "destination_airport", "route",
]
ANALYSIS_COLUMNS = ["arrival_delay", "is_delayed", "airline_code", "origin_airport",
                    "route", "scheduled_hour", "day_of_week", "month", "distance_category",
                    "has_precipitation", "weather_available", "airport_identifier_unresolved"]
WEATHER_BOUNDS = {"temperature_f": (-150, 150), "wind_speed_knots": (0, 250),
                  "precipitation_inches": (0, 20), "visibility_miles": (0, 200)}


def _require_columns(frame: pd.DataFrame, columns: list[str]) -> None:
    """Raise a useful schema error instead of a downstream ambiguous KeyError."""
    missing = set(columns) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")


def _file_hash(path: Path) -> str:
    """Hash a file incrementally without holding its bytes in memory."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def delay_summary(frame: pd.DataFrame, group: str) -> pd.DataFrame:
    """Calculate descriptive group metrics with Pandas, keeping unknown groups explicit."""
    _require_columns(frame, [group, "is_delayed", "arrival_delay"])
    result = frame.groupby(group, observed=True, dropna=False).agg(
        flight_count=("is_delayed", "size"), delayed_flight_count=("is_delayed", "sum"),
        mean_arrival_delay=("arrival_delay", "mean"), median_arrival_delay=("arrival_delay", "median")
    ).reset_index()
    result["delay_rate_pct"] = 100 * result.delayed_flight_count / result.flight_count
    return result


class DataProcessor:
    """Read source flights once in date-aligned chunks and retain an explicit audit trail.

    No source SQLite rows are modified. Clean eligible flights and unresolved airport
    records are written to separate Parquet directories. Only a compact selection of
    eligible columns is then read once for exact full-population EDA, including medians.
    """

    def __init__(self, database_path: Path = DEFAULT_DATABASE,
                 output_dir: Path = PROJECT_ROOT / "data/processed/stage2",
                 chunksize: int = 100_000, min_route_flights: int = 100) -> None:
        """Configure local paths, a positive read size and the route ranking threshold."""
        if chunksize < 1 or min_route_flights < 1:
            raise ValueError("chunksize and min_route_flights must be positive")
        self.database_path = Path(database_path)
        self.output_dir = Path(output_dir)
        self.chunksize = chunksize
        self.min_route_flights = min_route_flights
        self._iata: set[str] | None = None
        self._airlines: set[str] | None = None

    def _reference_codes(self) -> tuple[set[str], set[str]]:
        """Read the small reference keys once; no BTS-to-IATA mapping is inferred."""
        if not self.database_path.is_file():
            raise FileNotFoundError(f"SQLite database not found: {self.database_path}")
        if self._iata is None or self._airlines is None:
            with closing(get_connection(self.database_path)) as connection:
                self._iata = {row[0] for row in connection.execute(
                    "SELECT airport_code FROM airports WHERE code_system = 'IATA'")}
                self._airlines = {row[0] for row in connection.execute("SELECT airline_code FROM airlines")}
        return self._iata, self._airlines

    def load_data(self) -> Iterator[pd.DataFrame]:
        """Yield whole-date chunks, ensuring duplicate flight keys cannot straddle chunks.

        Date is part of the substantive duplicate key. Carrying the last raw date
        forward bounds duplicate checking to complete dates instead of storing millions
        of global Python keys. Read sizes may therefore exceed chunksize by one day.
        """
        self._reference_codes()
        columns = ", ".join(FLIGHT_COLUMNS)
        carry = pd.DataFrame()
        with closing(get_connection(self.database_path)) as connection:
            connection.execute("PRAGMA query_only = ON")
            for chunk in pd.read_sql_query(
                f"SELECT {columns} FROM flights ORDER BY flight_date, flight_id",
                connection, chunksize=self.chunksize
            ):
                if chunk.empty:
                    continue
                combined = pd.concat([carry, chunk], ignore_index=True)
                last_date = combined.flight_date.iloc[-1]
                last = combined.flight_date.eq(last_date)
                carry = combined.loc[last].copy()
                complete = combined.loc[~last].copy()
                if not complete.empty:
                    yield complete.reset_index(drop=True)
            if not carry.empty:
                yield carry.reset_index(drop=True)

    def diagnose_data(self, frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
        """Describe a supplied frame without changing it; process combines full-data diagnostics."""
        _require_columns(frame, FLIGHT_COLUMNS)
        if frame.empty:
            raise ValueError("Cannot diagnose an empty frame")
        quality = pd.DataFrame({
            "column": frame.columns, "dtype": frame.dtypes.astype(str).to_numpy(),
            "missing_count": frame.isna().sum().to_numpy(),
            "missing_pct": 100 * frame.isna().mean().to_numpy(),
            "unique_values": frame.nunique(dropna=True).to_numpy(),
        })
        key_duplicates = frame.duplicated(FLIGHT_KEY, keep=False).sum()
        exact_duplicates = frame.duplicated([c for c in FLIGHT_COLUMNS if c != "flight_id"]).sum()
        overview = pd.DataFrame({"metric": ["rows", "columns", "cancelled", "diverted",
            "unknown_arrival_delay", "duplicate_key_rows", "confirmed_duplicate_extra_rows"],
            "value": [len(frame), frame.shape[1], frame.cancelled.eq(1).sum(),
                      frame.diverted.eq(1).sum(), frame.arrival_delay.isna().sum(),
                      key_duplicates, exact_duplicates]})
        return {"quality": quality, "overview": overview,
                "descriptive": frame.select_dtypes(include="number").describe().T}

    def correct_data_types(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Coerce invalid scalars to missing and retain originals for identifier auditing."""
        _require_columns(frame, FLIGHT_COLUMNS)
        result = frame.copy()
        for name in ["origin_airport", "destination_airport"]:
            result[f"original_{name}"] = result[name].astype("string[pyarrow]")
        for name in ["origin_airport", "destination_airport", "airline_code"]:
            result[name] = result[name].astype("string[pyarrow]").str.strip().str.upper()
        for name in ["flight_date", "scheduled_departure"]:
            result[name] = pd.to_datetime(result[name], errors="coerce", format="mixed")
        for name in ["scheduled_departure_utc", "observed_at_utc"]:
            if name in result:
                result[name] = pd.to_datetime(result[name], errors="coerce", utc=True, format="mixed")
        for name in ["flight_number", "scheduled_hour", "cancelled", "diverted"]:
            numeric = pd.to_numeric(result[name], errors="coerce").replace([np.inf, -np.inf], np.nan)
            valid = numeric.mod(1).eq(0)
            if name in ["cancelled", "diverted"]:
                valid &= numeric.isin([0, 1])
            elif name == "scheduled_hour":
                valid &= numeric.between(0, 23)
            else:
                valid &= numeric.gt(0) & numeric.le(np.iinfo(np.int32).max)
            result[name] = numeric.where(valid).astype("Int32" if name == "flight_number" else "Int8")
        for name in ["arrival_delay", "departure_delay", "distance", *WEATHER_COLUMNS]:
            if name in result:
                result[name] = pd.to_numeric(result[name], errors="coerce").replace(
                    [np.inf, -np.inf], np.nan).astype("float64")
        return result

    def remove_duplicates(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Remove only exact stored-content repeats; flag conflicting key matches without deletion."""
        _require_columns(frame, FLIGHT_COLUMNS)
        content = [name for name in FLIGHT_COLUMNS if name != "flight_id"]
        result = frame.drop_duplicates(content).copy()
        result["ambiguous_duplicate"] = result.duplicated(FLIGHT_KEY, keep=False)
        return result

    def handle_anomalies(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Flag structural failures and mask suspect measurements, preserving genuine delay tails."""
        iata, airlines = self._reference_codes()
        result = frame.copy()
        result["airport_identifier_unresolved"] = (
            ~result.origin_airport.isin(iata) | ~result.destination_airport.isin(iata))
        numeric_airports = result.origin_airport.str.fullmatch(r"\d+").fillna(False) | result.destination_airport.str.fullmatch(r"\d+").fillna(False)
        invalid_airports = ((~result.origin_airport.isin(iata)
                             & ~result.origin_airport.str.fullmatch(r"\d+").fillna(False))
                            | (~result.destination_airport.isin(iata)
                               & ~result.destination_airport.str.fullmatch(r"\d+").fillna(False)))
        result["numeric_airport_identifier"] = numeric_airports
        result["invalid_identifier"] = invalid_airports | ~result.airline_code.isin(airlines)
        invalid_time = result.flight_date.isna() | result.scheduled_departure.isna() | result.scheduled_hour.isna()
        invalid_time |= result.scheduled_hour.ne(result.scheduled_departure.dt.hour).fillna(False)
        result["invalid_datetime"] = invalid_time
        result["invalid_status"] = result.cancelled.isna() | result.diverted.isna()
        result["structural_invalid"] = (result.invalid_datetime | result.invalid_identifier
                                        | result.invalid_status | result.flight_number.isna())
        result["distance_invalid"] = result.distance.le(0).fillna(False)
        result.loc[result.distance_invalid, "distance"] = np.nan
        result["extreme_arrival_delay"] = result.arrival_delay.abs().gt(1440).fillna(False)
        for name, (lower, upper) in WEATHER_BOUNDS.items():
            if name in result:
                invalid = result[name].notna() & ~result[name].between(lower, upper)
                result[f"{name}_invalid"] = invalid
                result.loc[invalid, name] = np.nan
        return result

    def handle_missing_values(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Keep unknown values and add missing indicators without learning any imputation statistic."""
        result = frame.copy()
        for name in ["distance", *WEATHER_COLUMNS]:
            if name in result:
                result[f"{name}_missing"] = result[name].isna()
        return result

    def filter_eligible_flights(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Keep known outcomes of noncancelled, nondiverted flights with usable core fields."""
        _require_columns(frame, ["cancelled", "diverted", "arrival_delay"])
        valid = frame.cancelled.eq(0) & frame.diverted.eq(0) & frame.arrival_delay.notna()
        if "structural_invalid" in frame:
            valid &= ~frame.structural_invalid
        return frame.loc[valid.fillna(False)].copy()

    def create_target(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Create a nullable binary target; unknown/excluded outcomes stay unknown."""
        _require_columns(frame, ["arrival_delay", "cancelled", "diverted"])
        result = frame.copy()
        eligible = result.arrival_delay.notna() & result.cancelled.eq(0) & result.diverted.eq(0)
        result["is_delayed"] = result.arrival_delay.gt(15).astype("Int8").where(eligible.fillna(False))
        return result

    def merge_weather(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Reuse the Stage 1 backward-60-minute SQL join, then validate a one-to-one Pandas merge."""
        _require_columns(frame, ["flight_id", "scheduled_departure_utc"])
        if frame.flight_id.isna().any() or frame.flight_id.duplicated().any():
            raise ValueError("Flight IDs must be present and unique before weather merge")
        if any(name in frame for name in ["observed_at_utc", *WEATHER_COLUMNS]):
            raise ValueError("Weather has already been joined to this frame")
        if frame.empty:
            raise ValueError("Cannot merge weather into an empty frame")
        fields = ", ".join(f"w.{name}" for name in ["observed_at_utc", *WEATHER_COLUMNS])
        with closing(get_connection(self.database_path)) as connection:
            weather = pd.read_sql_query(f"""
                SELECT f.flight_id, {fields} FROM flights f {WEATHER_JOIN}
                WHERE f.flight_id BETWEEN ? AND ? AND w.observed_at_utc IS NOT NULL
            """, connection, params=(int(frame.flight_id.min()), int(frame.flight_id.max())))
        result = frame.merge(weather, on="flight_id", how="left", validate="one_to_one", sort=False)
        if len(result) != len(frame) or not result.flight_id.is_unique:
            raise ValueError("Weather merge changed flight cardinality")
        observed = pd.to_datetime(result.observed_at_utc, utc=True, errors="coerce")
        scheduled = pd.to_datetime(result.scheduled_departure_utc, utc=True, errors="coerce")
        age = (scheduled - observed).dt.total_seconds().div(60)
        if (observed.notna() & ~age.between(0, 60)).any():
            raise ValueError("Weather observation violates the retrospective time window")
        result["observed_at_utc"] = observed
        result["weather_available"] = observed.notna()
        return result

    def engineer_features(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Create deterministic calendar, route, distance and retrospective weather features."""
        result = frame.copy()
        result["day_of_week"] = result.flight_date.dt.day_of_week.astype("Int8")
        result["month"] = result.flight_date.dt.month.astype("Int8")
        result["is_weekend"] = result.day_of_week.ge(5).astype("boolean")
        seasons = {12: "winter", 1: "winter", 2: "winter", 3: "spring", 4: "spring", 5: "spring",
                   6: "summer", 7: "summer", 8: "summer", 9: "autumn", 10: "autumn", 11: "autumn"}
        result["season"] = result.month.map(seasons).astype("category")
        result["time_of_day"] = pd.cut(result.scheduled_hour.astype("float64"),
            bins=[-1, 5, 11, 17, 23], labels=["night", "morning", "afternoon", "evening"])
        result["distance_category"] = pd.cut(result.distance, bins=[0, 500, 1500, np.inf],
                                             labels=["short", "medium", "long"])
        result["route"] = (result.origin_airport + " -> " + result.destination_airport).where(
            ~result.airport_identifier_unresolved).astype("string[pyarrow]")
        result["has_precipitation"] = result.precipitation_inches.gt(0).astype("boolean").where(
            result.precipitation_inches.notna())
        return result

    def prediction_features(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Select only planned predeparture inputs; weather and outcome fields are excluded."""
        _require_columns(frame, PREDICTION_FEATURES + ["airport_identifier_unresolved"])
        if frame.airport_identifier_unresolved.any():
            raise ValueError("Resolve or separately restrict airport identifiers before constructing ML inputs")
        return frame[PREDICTION_FEATURES].copy()

    def feature_dictionary(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Document engineered and audit variables and the explicit future model allowlist."""
        descriptions = {
            "flight_date": ("Original scheduled service date; calendar feature source", "date"),
            "scheduled_departure": ("Scheduled origin-local departure timestamp", "local datetime"),
            "scheduled_departure_utc": ("Scheduled UTC instant where timezone is verified", "UTC datetime"),
            "flight_number": ("Scheduled airline flight number", "identifier"),
            "original_origin_airport": ("Unmodified origin identifier from SQLite", "code"),
            "original_destination_airport": ("Unmodified destination identifier from SQLite", "code"),
            "airport_identifier_unresolved": ("Either airport lacks verified supplied IATA metadata", "boolean"),
            "numeric_airport_identifier": ("At least one original airport identifier is numeric", "boolean"),
            "scheduled_hour": ("Scheduled origin-local departure hour", "hour (0-23)"),
            "day_of_week": ("Flight-date weekday; Monday=0, Sunday=6", "day index"),
            "month": ("Flight-date calendar month", "month (1-12)"),
            "is_weekend": ("Saturday or Sunday flight date", "boolean"),
            "season": ("Northern Hemisphere calendar season", "category"),
            "time_of_day": ("Night 00-05, morning 06-11, afternoon 12-17, evening 18-23", "category"),
            "distance": ("Scheduled route distance", "miles"),
            "distance_category": ("Short <=500; medium (500,1500]; long >1500", "miles/category"),
            "airline_code": ("Supplied airline identifier", "code"),
            "origin_airport": ("Supplied origin identifier; numeric BTS IDs remain unresolved", "code"),
            "destination_airport": ("Supplied destination identifier", "code"),
            "route": ("IATA origin -> destination; missing when unresolved", "code pair"),
            "temperature_f": ("Retrospective station temperature", "degrees Fahrenheit"),
            "wind_speed_knots": ("Retrospective station wind speed", "knots"),
            "precipitation_inches": ("Retrospective reported hourly precipitation", "inches"),
            "visibility_miles": ("Retrospective visibility", "statute miles"),
            "has_precipitation": ("Known precipitation >0; unknown stays missing", "nullable boolean"),
            "weather_available": ("A station report matched the EDA time window", "boolean"),
            "arrival_delay": ("Observed arrival delay; negative means early", "minutes"),
            "departure_delay": ("Observed departure delay; excluded post-flight input", "minutes"),
            "is_delayed": ("Target: known arrival delay strictly greater than 15 minutes", "0/1"),
            "cancelled": ("Outcome used for eligibility only", "0/1"),
            "diverted": ("Outcome used for eligibility only", "0/1"),
        }
        rows = []
        for name in frame.columns:
            description, unit = descriptions.get(name, (name.replace("_", " ").capitalize() + " (audit metadata)", "n/a"))
            known_schedule = ["flight_date", "flight_number", "scheduled_departure", "scheduled_departure_utc",
                              "original_origin_airport", "original_destination_airport",
                              "airport_identifier_unresolved", "numeric_airport_identifier"]
            before = "Yes" if name in PREDICTION_FEATURES + known_schedule else "No / audit only"
            if name in WEATHER_COLUMNS + ["has_precipitation", "weather_available"]:
                before = "Historical timestamp only; real-time availability unverified"
            rows.append([name, description, str(frame[name].dtype), unit, before,
                         "Planned, after split" if name in PREDICTION_FEATURES else "No"])
        return pd.DataFrame(rows, columns=["Feature", "Description", "Data Type", "Unit",
                                          "Available Before Departure", "Used for Prediction"])

    def create_eda_tables(self, frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
        """Build full-population groupby, pivot and histogram tables without fitting a model."""
        _require_columns(frame, ANALYSIS_COLUMNS)
        if frame.empty:
            raise ValueError("No eligible flights remain for EDA")
        tables = {f"delay_by_{group}": delay_summary(frame, group) for group in
                  ["airline_code", "scheduled_hour", "day_of_week", "month", "distance_category"]}
        identified = frame.loc[~frame.airport_identifier_unresolved]
        routes = delay_summary(identified, "route")
        tables["delay_by_route"] = routes.loc[routes.flight_count.ge(self.min_route_flights)].sort_values(
            ["delay_rate_pct", "flight_count", "route"], ascending=[False, False, True])
        weather = frame.loc[frame.weather_available].copy()
        weather["weather_condition"] = weather.has_precipitation.map(
            {True: "reported precipitation", False: "no reported precipitation"}).fillna("unknown precipitation")
        weather["airport_weather_group"] = weather.origin_airport + ": " + weather.weather_condition
        tables["delay_by_weather"] = delay_summary(weather, "airport_weather_group")
        coverage = frame.groupby(["origin_airport", "month"], observed=True, dropna=False).agg(
            flight_count=("is_delayed", "size"), matched_flights=("weather_available", "sum")).reset_index()
        coverage["coverage_pct"] = 100 * coverage.matched_flights / coverage.flight_count
        tables["weather_coverage"] = coverage
        route_coverage = frame.groupby("month", observed=True).agg(
            flight_count=("is_delayed", "size"), unresolved_flights=("airport_identifier_unresolved", "sum")).reset_index()
        route_coverage["identified_flights"] = route_coverage.flight_count - route_coverage.unresolved_flights
        route_coverage["identified_pct"] = 100 * route_coverage.identified_flights / route_coverage.flight_count
        tables["route_coverage"] = route_coverage
        pivot = frame.pivot_table(index="day_of_week", columns="scheduled_hour", values="is_delayed",
                                  aggfunc="mean", observed=True) * 100
        tables["weekday_hour_pivot"] = pivot.reindex(index=range(7), columns=range(24))
        counts = frame.is_delayed.value_counts().reindex([0, 1], fill_value=0).sort_index()
        tables["class_balance"] = pd.DataFrame({"is_delayed": counts.index, "flight_count": counts.values,
                                                "percentage": 100 * counts.values / len(frame)})
        values = frame.arrival_delay.to_numpy(dtype=float)
        histogram, edges = np.histogram(values, bins=100)
        tables["arrival_delay_histogram"] = pd.DataFrame(
            {"bin_left": edges[:-1], "bin_right": edges[1:], "flight_count": histogram})
        tables["eligible_delay_statistics"] = frame[["arrival_delay"]].describe(
            percentiles=[.01, .25, .5, .75, .95, .99]).T.reset_index(names="column")
        return tables

    def _fingerprint(self) -> dict[str, str | int]:
        """Identify the input snapshot and processing/join implementation for safe cache reuse."""
        return {"database_sha256": _file_hash(self.database_path),
                "processing_sha256": _file_hash(Path(__file__)),
                "queries_sha256": _file_hash(PROJECT_ROOT / "src/queries.py"),
                "min_route_flights": self.min_route_flights}

    def load_results(self) -> dict[str, pd.DataFrame]:
        """Read the small report tables, not the multi-million-row cleaned dataset."""
        manifest = self.output_dir / "manifest.json"
        if not manifest.is_file():
            raise FileNotFoundError("Stage 2 outputs are absent; run python -m src.processing")
        names = json.loads(manifest.read_text(encoding="utf-8"))["tables"]
        return {name: pd.read_parquet(self.output_dir / f"{name}.parquet") for name in names}

    def process(self, reuse_existing: bool = False) -> dict[str, pd.DataFrame]:
        """Run audited cleaning, save eligible and unresolved records, and calculate exact EDA.

        Cache reuse requires matching SHA-256 hashes of the database and pipeline code.
        A manifest is published last; failed runs cannot be mistaken for complete outputs.
        """
        self._reference_codes()
        fingerprint = self._fingerprint()
        manifest_path = self.output_dir / "manifest.json"
        if reuse_existing and manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest["fingerprint"] == fingerprint:
                return self.load_results()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        manifest_path.unlink(missing_ok=True)
        for directory in ["cleaned", "unresolved_airports"]:
            folder = self.output_dir / directory
            folder.mkdir(exist_ok=True)
            for part in folder.glob("part-*.parquet"):
                part.unlink()
        totals = dict.fromkeys(["input", "duplicates", "structural", "cancelled", "diverted", "unknown_target", "eligible"], 0)
        before: dict = {}
        after: dict = {}
        numeric: dict[str, list[np.ndarray]] = {name: [] for name in
            ["arrival_delay", "departure_delay", "distance", "scheduled_hour", *WEATHER_COLUMNS]}
        anomalies: dict[str, int] = {}
        feature_dictionary = pd.DataFrame()
        for index, raw in enumerate(self.load_data()):
            joined = self.merge_weather(raw)
            self._accumulate_quality(before, joined)
            for name in numeric:
                numeric[name].append(pd.to_numeric(joined[name], errors="coerce").dropna().to_numpy(dtype=float))
            totals["input"] += len(joined)
            typed = self.correct_data_types(joined)
            deduplicated = self.remove_duplicates(typed)
            totals["duplicates"] += len(typed) - len(deduplicated)
            checked = self.handle_missing_values(self.handle_anomalies(deduplicated))
            for name in [c for c in checked if c.endswith("_invalid")] + [
                "invalid_identifier", "invalid_datetime", "invalid_status", "extreme_arrival_delay",
                "ambiguous_duplicate", "airport_identifier_unresolved", "numeric_airport_identifier"]:
                anomalies[name] = anomalies.get(name, 0) + int(checked[name].sum())
            unresolved = checked.loc[checked.airport_identifier_unresolved]
            if not unresolved.empty:
                unresolved.to_parquet(self.output_dir / "unresolved_airports" / f"part-{index:04d}.parquet", index=False)
            remaining = checked.loc[~checked.structural_invalid]
            totals["structural"] += len(checked) - len(remaining)
            totals["cancelled"] += int(remaining.cancelled.eq(1).sum())
            remaining = remaining.loc[~remaining.cancelled.eq(1)]
            totals["diverted"] += int(remaining.diverted.eq(1).sum())
            remaining = remaining.loc[~remaining.diverted.eq(1)]
            totals["unknown_target"] += int(remaining.arrival_delay.isna().sum())
            cleaned = self.filter_eligible_flights(checked)
            cleaned = self.engineer_features(self.create_target(cleaned))
            if not cleaned.empty:
                assert cleaned.flight_id.is_unique and cleaned.is_delayed.notna().all()
                assert cleaned.is_delayed.isin([0, 1]).all()
                assert cleaned.is_delayed.eq(cleaned.arrival_delay.gt(15).astype("Int8")).all()
                self._accumulate_quality(after, cleaned[joined.columns])
                cleaned.to_parquet(self.output_dir / "cleaned" / f"part-{index:04d}.parquet", index=False)
                totals["eligible"] += len(cleaned)
                if feature_dictionary.empty:
                    feature_dictionary = self.feature_dictionary(cleaned)
            print(f"Processed {totals['input']:,} source rows; {totals['eligible']:,} eligible", flush=True)
        if totals["input"] == 0 or totals["eligible"] == 0:
            raise ValueError("No input or eligible flights found")
        quality_before = self._quality_table(before, totals["input"])
        quality_after = self._quality_table(after, totals["eligible"])
        quality = quality_before.merge(quality_after, on="column", how="outer", suffixes=("_before", "_after"), validate="one_to_one")
        stats = []
        for name, arrays in numeric.items():
            values = np.concatenate(arrays)
            series = pd.Series(values)
            description = series.describe(percentiles=[.01, .25, .5, .75, .95, .99]).to_dict()
            q1, q3 = series.quantile([.25, .75])
            iqr = q3 - q1
            description.update(column=name, iqr=iqr,
                below_iqr_fence=int(np.sum(values < q1 - 1.5 * iqr)),
                above_iqr_fence=int(np.sum(values > q3 + 1.5 * iqr)))
            stats.append(description)
        del before, after, numeric, arrays, values, series
        del raw, joined, typed, deduplicated, checked, remaining, cleaned, unresolved
        tables = {"data_quality_summary": quality, "raw_descriptive_statistics": pd.DataFrame(stats),
                  "anomalies": pd.DataFrame({"issue": anomalies.keys(), "row_count": anomalies.values()}),
                  "feature_dictionary": feature_dictionary}
        running = totals["input"]
        audit = [["Input SQLite flights", running, 0, running]]
        for name in ["duplicates", "structural", "cancelled", "diverted", "unknown_target"]:
            removed = totals[name]
            audit.append([name, running, removed, running - removed])
            running -= removed
        assert running == totals["eligible"]
        tables["cleaning_audit"] = pd.DataFrame(audit, columns=["stage", "before_rows", "removed_rows", "after_rows"])
        # Read only compact EDA columns once; the rich cleaned dataset stays partitioned on disk.
        analysis = pd.read_parquet(self.output_dir / "cleaned", columns=ANALYSIS_COLUMNS)
        if len(analysis) != totals["eligible"]:
            raise ValueError("Persisted eligible row count does not match the audit")
        tables.update(self.create_eda_tables(analysis))
        for name, table in tables.items():
            table.to_parquet(self.output_dir / f"{name}.parquet", index=True)
        manifest_path.write_text(json.dumps({"fingerprint": fingerprint, "counts": totals,
            "tables": list(tables), "weather_policy": "retrospective <= departure, age <=60 minutes",
            "prediction_cutoff": "scheduled departure minus 30 minutes; weather excluded until latency verified"}, indent=2) + "\n", encoding="utf-8")
        return tables

    @staticmethod
    def _accumulate_quality(state: dict, frame: pd.DataFrame) -> None:
        """Accumulate exact nonmissing unique values and missing counts across chunks.

        flight_id is a source PRIMARY KEY and all joins preserve it, so its unique
        count is the row count, avoiding a Python set with 5.8 million identifiers.
        """
        for name in frame:
            item = state.setdefault(name, {"dtype": str(frame[name].dtype), "missing": 0, "values": set()})
            item["missing"] += int(frame[name].isna().sum())
            if name != "flight_id":
                item["values"].update(frame[name].dropna().unique())

    @staticmethod
    def _quality_table(state: dict, count: int) -> pd.DataFrame:
        """Materialize exact full-population quality statistics from the streaming state."""
        return pd.DataFrame([{"column": name, "dtype": item["dtype"],
            "missing_count": item["missing"], "missing_pct": 100 * item["missing"] / count,
            "unique_values": count if name == "flight_id" else len(item["values"])}
            for name, item in state.items()])


def main() -> None:
    """Run Stage 2 on real SQLite data and print the exact sequential cleaning audit."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=DEFAULT_DATABASE)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "data/processed/stage2")
    parser.add_argument("--chunksize", type=int, default=100_000)
    parser.add_argument("--min-route-flights", type=int, default=100)
    parser.add_argument("--reuse-existing", action="store_true")
    args = parser.parse_args()
    processor = DataProcessor(args.database, args.output_dir, args.chunksize, args.min_route_flights)
    try:
        tables = processor.process(reuse_existing=args.reuse_existing)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Processing failed: {error}\n")
    print(tables["cleaning_audit"].to_string(index=False))
    print(tables["class_balance"].to_string(index=False))


if __name__ == "__main__":
    main()
