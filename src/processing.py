"""Auditable, chunked cleaning and descriptive EDA of the Stage 1 SQLite snapshot.

Weather is retrospective: the future prediction cutoff is 30 minutes before
scheduled departure, so unverified historical weather is excluded from the ML allowlist.
"""

import argparse
from collections.abc import Iterator
from contextlib import closing
import hashlib
import json
import logging
from pathlib import Path
import shutil
import sqlite3
import sys
import tempfile

import numpy as np
import pandas as pd

from src.database import (DEFAULT_DATABASE, PROJECT_ROOT, get_connection,
                          validate_file_path, validate_positive_integer)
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
EXCLUDED_PREDICTION_FEATURES = {
    "arrival_delay", "departure_delay", "is_delayed", "cancelled", "diverted",
    "actual_arrival", "actual_departure", "air_time", "taxi_in", "taxi_out",
    "air_system_delay", "security_delay", "airline_delay", "late_aircraft_delay", "weather_delay",
    "delay_rate_pct", "mean_arrival_delay", "median_arrival_delay",
    *WEATHER_COLUMNS, "has_precipitation", "weather_available",
}
LOGGER = logging.getLogger(__name__)


def _require_columns(frame: pd.DataFrame, columns: list[str], *, nonempty: bool = False) -> None:
    """Raise a useful schema error instead of a downstream ambiguous KeyError."""
    if not isinstance(frame, pd.DataFrame):
        raise ValueError("Input must be a pandas DataFrame")
    if not frame.columns.is_unique:
        raise ValueError("DataFrame column names must be unique")
    missing = set(columns) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")
    if nonempty and frame.empty:
        raise ValueError("Input DataFrame must not be empty")


def _require_numeric(frame: pd.DataFrame, columns: list[str]) -> None:
    """Require finite numeric values or missing data after the explicit type-correction step."""
    _require_columns(frame, columns)
    for name in columns:
        values = frame[name].dropna()
        if not values.empty and (not pd.api.types.is_numeric_dtype(values)
                                 or values.isin([np.inf, -np.inf]).any()):
            raise ValueError(f"Column {name} must contain finite numeric values or missing data; run correct_data_types first")


def _require_binary(frame: pd.DataFrame, columns: list[str]) -> None:
    """Accept nullable binary flags, rejecting unexpected status labels explicitly."""
    _require_numeric(frame, columns)
    for name in columns:
        if not frame[name].dropna().isin([0, 1]).all():
            raise ValueError(f"Column {name} must contain only 0, 1 or missing values")


def _require_datetime(frame: pd.DataFrame, columns: list[str]) -> None:
    """Explain an uncorrected datetime column before accessing the Pandas dt accessor."""
    _require_columns(frame, columns)
    for name in columns:
        if not pd.api.types.is_datetime64_any_dtype(frame[name]):
            raise ValueError(f"Column {name} must have datetime dtype; run correct_data_types first")


def _file_hash(path: Path) -> str:
    """Hash a file incrementally without holding its bytes in memory."""
    digest = hashlib.sha256()
    path = validate_file_path(path, "hash input")
    try:
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
    except PermissionError as error:
        raise PermissionError(f"Cannot read {path} to calculate SHA-256: {error}") from error
    return digest.hexdigest()


def delay_summary(frame: pd.DataFrame, group: str) -> pd.DataFrame:
    """Calculate descriptive group metrics with Pandas, keeping unknown groups explicit."""
    _require_columns(frame, [group, "is_delayed", "arrival_delay"])
    _require_numeric(frame, ["arrival_delay"])
    _require_binary(frame, ["is_delayed"])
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
        validate_positive_integer(chunksize, "chunksize")
        validate_positive_integer(min_route_flights, "min_route_flights")
        try:
            self.database_path = Path(database_path)
            self.output_dir = Path(output_dir)
        except TypeError as error:
            raise ValueError("database_path and output_dir must be filesystem paths") from error
        self.chunksize = chunksize
        self.min_route_flights = min_route_flights
        self._iata: set[str] | None = None
        self._airlines: set[str] | None = None

    def _reference_codes(self) -> tuple[set[str], set[str]]:
        """Read the small reference keys once; no BTS-to-IATA mapping is inferred."""
        validate_file_path(self.database_path, "SQLite database")
        if self._iata is None or self._airlines is None:
            with closing(get_connection(self.database_path, read_only=True)) as connection:
                self._validate_schema(connection)
                self._iata = {row[0] for row in connection.execute(
                    "SELECT airport_code FROM airports WHERE code_system = 'IATA'")}
                self._airlines = {row[0] for row in connection.execute("SELECT airline_code FROM airlines")}
        return self._iata, self._airlines

    @staticmethod
    def _validate_schema(connection: sqlite3.Connection) -> None:
        """Check selected source columns and primary keys before writing any output artifacts."""
        required = {"flights": FLIGHT_COLUMNS, "airports": ["airport_code", "code_system"],
                    "airlines": ["airline_code"], "weather": ["airport_code", "observed_at_utc", *WEATHER_COLUMNS]}
        keys = {"flights": {"flight_id"}, "airports": {"airport_code"},
                "airlines": {"airline_code"}, "weather": {"airport_code", "observed_at_utc"}}
        for table, columns in required.items():
            info = connection.execute(f"PRAGMA table_info({table})").fetchall()
            missing = set(columns) - {row[1] for row in info}
            if missing:
                raise sqlite3.OperationalError(f"Invalid SQLite schema: {table} is missing columns {', '.join(sorted(missing))}")
            if {row[1] for row in info if row[5]} != keys[table]:
                raise sqlite3.OperationalError(f"Invalid SQLite schema: {table} has an unexpected primary key")

    def _read_sql(self, sql: str, params: tuple = ()) -> pd.DataFrame:
        """Translate Pandas' SQLite wrapper errors while closing the read-only connection."""
        try:
            with closing(get_connection(self.database_path, read_only=True)) as connection:
                return pd.read_sql_query(sql, connection, params=params)
        except pd.errors.DatabaseError as error:
            raise sqlite3.DatabaseError(f"Cannot query SQLite database {self.database_path}: {error}") from error

    def load_data(self) -> Iterator[pd.DataFrame]:
        """Yield whole-date chunks, ensuring duplicate flight keys cannot straddle chunks.

        Date is part of the substantive duplicate key. Carrying the last raw date
        forward bounds duplicate checking to complete dates instead of storing millions
        of global Python keys. Read sizes may therefore exceed chunksize by one day.
        """
        self._reference_codes()
        columns = ", ".join(FLIGHT_COLUMNS)
        carry = pd.DataFrame()
        with closing(get_connection(self.database_path, read_only=True)) as connection:
            self._validate_schema(connection)
            chunks = pd.read_sql_query(
                f"SELECT {columns} FROM flights ORDER BY flight_date, flight_id",
                connection, chunksize=self.chunksize
            )
            for chunk in chunks:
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
        _require_columns(frame, FLIGHT_COLUMNS, nonempty=True)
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
        numeric = frame.select_dtypes(include="number")
        return {"quality": quality, "overview": overview,
                "descriptive": numeric.describe().T if numeric.shape[1] else pd.DataFrame()}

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
        _require_columns(frame, FLIGHT_COLUMNS)
        _require_datetime(frame, ["flight_date", "scheduled_departure"])
        _require_numeric(frame, ["scheduled_hour", "distance", "arrival_delay"])
        _require_binary(frame, ["cancelled", "diverted"])
        for name in ["origin_airport", "destination_airport", "airline_code"]:
            if not frame[name].dropna().map(lambda value: isinstance(value, str)).all():
                raise ValueError(f"Column {name} must contain string identifiers; run correct_data_types first")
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
        _require_columns(frame, ["distance"])
        result = frame.copy()
        for name in ["distance", *WEATHER_COLUMNS]:
            if name in result:
                result[f"{name}_missing"] = result[name].isna()
        return result

    def filter_eligible_flights(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Keep known outcomes of noncancelled, nondiverted flights with usable core fields."""
        _require_columns(frame, ["cancelled", "diverted", "arrival_delay"])
        _require_numeric(frame, ["arrival_delay"])
        _require_binary(frame, ["cancelled", "diverted"])
        valid = frame.cancelled.eq(0) & frame.diverted.eq(0) & frame.arrival_delay.notna()
        if "structural_invalid" in frame:
            valid &= ~frame.structural_invalid
        return frame.loc[valid.fillna(False)].copy()

    def create_target(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Create a nullable binary target; unknown/excluded outcomes stay unknown."""
        _require_columns(frame, ["arrival_delay", "cancelled", "diverted"])
        _require_numeric(frame, ["arrival_delay"])
        _require_binary(frame, ["cancelled", "diverted"])
        result = frame.copy()
        eligible = result.arrival_delay.notna() & result.cancelled.eq(0) & result.diverted.eq(0)
        result["is_delayed"] = result.arrival_delay.gt(15).astype("Int8").where(eligible.fillna(False))
        assert result.is_delayed.dropna().isin([0, 1]).all(), "Known targets must be binary"
        assert result.loc[~eligible.fillna(False), "is_delayed"].isna().all(), "Excluded outcomes must not receive a target"
        return result

    def merge_weather(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Reuse the Stage 1 backward-60-minute SQL join, then validate a one-to-one Pandas merge."""
        _require_columns(frame, ["flight_id", "scheduled_departure_utc"], nonempty=True)
        _require_numeric(frame, ["flight_id"])
        if frame.flight_id.isna().any() or frame.flight_id.duplicated().any():
            raise ValueError("Flight IDs must be present and unique before weather merge")
        if any(name in frame for name in ["observed_at_utc", *WEATHER_COLUMNS]):
            raise ValueError("Weather has already been joined to this frame")
        if not frame.flight_id.gt(0).all() or not frame.flight_id.mod(1).eq(0).all():
            raise ValueError("Flight IDs must be positive integers before weather merge")
        fields = ", ".join(f"w.{name}" for name in ["observed_at_utc", *WEATHER_COLUMNS])
        weather = self._read_sql(f"""
                SELECT f.flight_id, {fields} FROM flights f {WEATHER_JOIN}
                WHERE f.flight_id BETWEEN ? AND ? AND w.observed_at_utc IS NOT NULL
            """, params=(int(frame.flight_id.min()), int(frame.flight_id.max())))
        try:
            result = frame.merge(weather, on="flight_id", how="left", validate="one_to_one", sort=False)
        except pd.errors.MergeError as error:
            raise ValueError(f"Weather merge must match at most one report per flight: {error}") from error
        if len(result) != len(frame) or not result.flight_id.is_unique:
            raise ValueError("Weather merge changed flight cardinality")
        observed = pd.to_datetime(result.observed_at_utc, utc=True, errors="coerce")
        if (result.observed_at_utc.notna() & observed.isna()).any():
            raise ValueError("Weather join returned an invalid observation timestamp")
        scheduled = pd.to_datetime(result.scheduled_departure_utc, utc=True, errors="coerce")
        age = (scheduled - observed).dt.total_seconds().div(60)
        if (observed.notna() & ~age.between(0, 60)).any():
            raise ValueError("Weather observation violates the retrospective time window")
        result["observed_at_utc"] = observed
        result["weather_available"] = observed.notna()
        assert len(result) == len(frame), "Weather JOIN must preserve the input row count"
        assert result.flight_id.is_unique, "Weather JOIN must preserve unique flight IDs"
        return result

    def engineer_features(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Create deterministic calendar, route, distance and retrospective weather features."""
        _require_columns(frame, ["flight_date", "scheduled_hour", "distance", "origin_airport",
                                 "destination_airport", "airport_identifier_unresolved", "precipitation_inches"])
        _require_datetime(frame, ["flight_date"])
        _require_numeric(frame, ["scheduled_hour", "distance", "precipitation_inches"])
        _require_binary(frame, ["airport_identifier_unresolved"])
        if frame.airport_identifier_unresolved.isna().any():
            raise ValueError("Feature engineering requires known airport resolution flags")
        if frame.flight_date.isna().any() or frame.scheduled_hour.isna().any() or not (
                frame.scheduled_hour.between(0, 23) & frame.scheduled_hour.mod(1).eq(0)).all():
            raise ValueError("Feature engineering requires valid dates and scheduled_hour integers in 0-23")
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
        assert result.scheduled_hour.between(0, 23).all(), "Valid scheduled hours must be 0-23"
        return result

    def prediction_features(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Select only planned predeparture inputs; weather and outcome fields are excluded."""
        _require_columns(frame, PREDICTION_FEATURES + ["airport_identifier_unresolved"])
        _require_binary(frame, ["airport_identifier_unresolved"])
        if frame.airport_identifier_unresolved.isna().any():
            raise ValueError("Airport resolution status must not be missing for prediction inputs")
        if frame.airport_identifier_unresolved.any():
            raise ValueError("Resolve or separately restrict airport identifiers before constructing ML inputs")
        forbidden = set(PREDICTION_FEATURES) & EXCLUDED_PREDICTION_FEATURES
        if forbidden:
            raise ValueError(f"Prediction allowlist contains excluded features: {', '.join(sorted(forbidden))}")
        result = frame[PREDICTION_FEATURES].copy()
        assert not set(result) & EXCLUDED_PREDICTION_FEATURES, "Prediction inputs must not contain target leakage"
        return result

    def feature_dictionary(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Document engineered and audit variables and the explicit future model allowlist."""
        _require_columns(frame, [])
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
        _require_numeric(frame, ["arrival_delay", "scheduled_hour"])
        _require_binary(frame, ["is_delayed", "weather_available", "airport_identifier_unresolved"])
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
        manifest = self._read_manifest()
        tables = {}
        for name in manifest["tables"]:
            path = validate_file_path(self.output_dir / f"{name}.parquet", "processed Parquet")
            try:
                tables[name] = pd.read_parquet(path)
            except PermissionError as error:
                raise PermissionError(f"Cannot read processed table {path}: {error}") from error
            except ValueError as error:
                raise ValueError(f"Invalid processed Parquet table {path}: {error}") from error
        self.validate_cleaning_audit(tables["cleaning_audit"], manifest["counts"]["eligible"])
        return tables

    def _read_manifest(self) -> dict:
        """Validate cache metadata and restrict table names to safe single filenames."""
        path = validate_file_path(self.output_dir / "manifest.json", "processed manifest")
        try:
            manifest = json.loads(path.read_text(encoding="utf-8"))
        except (ValueError, UnicodeError) as error:
            raise ValueError(f"Invalid processed manifest {path}: {error}") from error
        except PermissionError as error:
            raise PermissionError(f"Cannot read processed manifest {path}: {error}") from error
        if not isinstance(manifest, dict):
            raise ValueError(f"Processed manifest must be a JSON object: {path}")
        names, counts = manifest.get("tables"), manifest.get("counts")
        if (not isinstance(names, list) or not names
                or not all(isinstance(name, str) and name.isidentifier() for name in names)
                or len(names) != len(set(names))
                or not {"cleaning_audit", "class_balance", "feature_dictionary"}.issubset(names)
                or not isinstance(counts, dict) or not isinstance(manifest.get("fingerprint"), dict)
                or isinstance(counts.get("eligible"), bool)
                or not isinstance(counts.get("eligible"), int) or counts["eligible"] < 0):
            raise ValueError(f"Invalid processed manifest schema: {path}")
        return manifest

    def _validate_output_directory(self) -> Path:
        """Reject source ancestors, files and unrelated directories before replacing outputs."""
        output = self.output_dir.resolve()
        if self.database_path.resolve().is_relative_to(output):
            raise ValueError(f"Processed output directory must not contain the source database: {output}")
        if output.exists():
            if not output.is_dir():
                raise ValueError(f"Processed output path must be a directory: {output}")
            entries = {path.name for path in output.iterdir()}
            if entries:
                manifest = self._read_manifest()
                owned = {"manifest.json", "cleaned", "unresolved_airports", "figures"}
                owned.update(f"{name}.parquet" for name in manifest["tables"])
                if entries - owned:
                    raise ValueError(f"Processed output directory contains unrelated files: {sorted(entries - owned)}")
        return output

    def process(self, reuse_existing: bool = False) -> dict[str, pd.DataFrame]:
        """Run audited cleaning, save eligible and unresolved records, and calculate exact EDA.

        Cache reuse requires matching SHA-256 hashes of the database and pipeline code.
        Build in a sibling staging directory. Publication failures restore the previous
        snapshot; an unsuccessful rollback retains its backup and reports the path.
        """
        if not isinstance(reuse_existing, bool):
            raise ValueError("reuse_existing must be a boolean")
        self._reference_codes()
        output = self._validate_output_directory()
        fingerprint = self._fingerprint()
        manifest_path = self.output_dir / "manifest.json"
        if reuse_existing and manifest_path.is_file():
            manifest = self._read_manifest()
            if manifest["fingerprint"] == fingerprint:
                return self.load_results()
        output.parent.mkdir(parents=True, exist_ok=True)
        stage = Path(tempfile.mkdtemp(prefix=f".{output.name}-staging-", dir=output.parent)).resolve()
        # Every recursive cleanup/move stays in this newly created, explicitly checked parent.
        if stage.parent != output.parent:
            raise ValueError("Staging directory escaped the processed output parent")
        snapshot, backup = stage / "snapshot", stage / "previous"
        retain_backup = False
        try:
            snapshot.mkdir()
            tables = self._process_snapshot(snapshot, fingerprint)
            if output.exists():
                output.rename(backup)
            try:
                snapshot.rename(output)
            except OSError as error:
                if backup.exists():
                    try:
                        backup.rename(output)
                    except OSError as rollback_error:
                        retain_backup = True
                        raise OSError(f"Cannot publish results to {output} ({error}); previous results are preserved at {backup}; restore failed: {rollback_error}") from rollback_error
                raise type(error)(f"Cannot publish processed results to {output}: {error}") from error
            return tables
        finally:
            if not retain_backup:
                try:
                    shutil.rmtree(stage)
                except OSError as error:
                    LOGGER.warning("Could not remove owned staging directory %s: %s", stage, error)

    def _process_snapshot(self, output_dir: Path, fingerprint: dict) -> dict[str, pd.DataFrame]:
        """Build a complete set of artifacts in an isolated, newly created directory."""
        manifest_path = output_dir / "manifest.json"
        for directory in ["cleaned", "unresolved_airports"]:
            (output_dir / directory).mkdir()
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
                unresolved.to_parquet(output_dir / "unresolved_airports" / f"part-{index:04d}.parquet", index=False)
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
                assert set(ANALYSIS_COLUMNS).issubset(cleaned.columns), "Processed analysis columns must exist"
                assert cleaned.flight_id.is_unique and cleaned.is_delayed.notna().all(), "Eligible targets and IDs must be present and unique"
                assert cleaned.is_delayed.isin([0, 1]).all(), "Eligible targets must be binary"
                assert cleaned.is_delayed.eq(cleaned.arrival_delay.gt(15).astype("Int8")).all(), "Targets must match the strict 15-minute boundary"
                self._accumulate_quality(after, cleaned[joined.columns])
                cleaned.to_parquet(output_dir / "cleaned" / f"part-{index:04d}.parquet", index=False)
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
        assert running == totals["eligible"], "Every input row must reconcile with the sequential cleaning audit"
        tables["cleaning_audit"] = pd.DataFrame(audit, columns=["stage", "before_rows", "removed_rows", "after_rows"])
        self.validate_cleaning_audit(tables["cleaning_audit"], totals["eligible"])
        # Read only compact EDA columns once; the rich cleaned dataset stays partitioned on disk.
        analysis = pd.read_parquet(output_dir / "cleaned", columns=ANALYSIS_COLUMNS)
        if len(analysis) != totals["eligible"]:
            raise ValueError("Persisted eligible row count does not match the audit")
        tables.update(self.create_eda_tables(analysis))
        for name, table in tables.items():
            table.to_parquet(output_dir / f"{name}.parquet", index=True)
        manifest_path.write_text(json.dumps({"fingerprint": fingerprint, "counts": totals,
            "tables": list(tables), "weather_policy": "retrospective <= departure, age <=60 minutes",
            "prediction_cutoff": "scheduled departure minus 30 minutes; weather excluded until latency verified"}, indent=2) + "\n", encoding="utf-8")
        return tables

    @staticmethod
    def validate_cleaning_audit(audit: pd.DataFrame, eligible_rows: int) -> None:
        """Check nonnegative integer counts, step continuity and exact row conservation."""
        columns = ["stage", "before_rows", "removed_rows", "after_rows"]
        _require_columns(audit, columns, nonempty=True)
        _require_numeric(audit, columns[1:])
        if isinstance(eligible_rows, bool) or not isinstance(eligible_rows, int) or eligible_rows < 0:
            raise ValueError("eligible_rows must be a nonnegative integer")
        counts = audit[columns[1:]]
        if counts.isna().any().any() or (counts < 0).any().any() or counts.mod(1).ne(0).any().any():
            raise ValueError("Cleaning audit counts must be nonnegative integers without missing values")
        if not audit.stage.is_unique or not audit.before_rows.sub(audit.removed_rows).eq(audit.after_rows).all():
            raise ValueError("Cleaning audit contains repeated stages or inconsistent row removals")
        if not np.array_equal(audit.before_rows.iloc[1:].to_numpy(), audit.after_rows.iloc[:-1].to_numpy()):
            raise ValueError("Cleaning audit steps do not form a continuous row-count chain")
        if int(audit.after_rows.iloc[-1]) != eligible_rows:
            raise ValueError("Cleaning audit final count does not match eligible rows")
        assert int(audit.before_rows.iloc[0] - audit.removed_rows.sum()) == eligible_rows, "Audit removals must conserve rows"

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
    try:
        processor = DataProcessor(args.database, args.output_dir, args.chunksize, args.min_route_flights)
        tables = processor.process(reuse_existing=args.reuse_existing)
    except (OSError, ValueError, sqlite3.Error, pd.errors.DatabaseError) as error:
        parser.exit(1, f"Processing failed: {error}\n")
    print(tables["cleaning_audit"].to_string(index=False))
    print(tables["class_balance"].to_string(index=False))


if __name__ == "__main__":
    main()
