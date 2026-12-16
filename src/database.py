"""Create a constrained SQLite database from the documented flight and IEM CSVs."""

import argparse
from collections.abc import Iterator
from contextlib import closing, contextmanager
import json
from pathlib import Path
import sqlite3
import stat
import tempfile

import pandas as pd

from src.fetch_weather import STATION_TIMEZONES

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATABASE = PROJECT_ROOT / "data/processed/flights.sqlite3"
SCHEMA = """
CREATE TABLE IF NOT EXISTS airports (
    airport_code TEXT PRIMARY KEY NOT NULL,
    code_system TEXT NOT NULL CHECK(code_system IN ('IATA', 'BTS_ID')),
    name TEXT, city TEXT, state TEXT, country TEXT,
    latitude REAL CHECK(latitude BETWEEN -90 AND 90),
    longitude REAL CHECK(longitude BETWEEN -180 AND 180),
    timezone TEXT
);
CREATE TABLE IF NOT EXISTS airlines (
    airline_code TEXT PRIMARY KEY NOT NULL, name TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS flights (
    flight_id INTEGER PRIMARY KEY,
    flight_date TEXT NOT NULL,
    airline_code TEXT NOT NULL REFERENCES airlines(airline_code),
    flight_number INTEGER NOT NULL,
    origin_airport TEXT NOT NULL REFERENCES airports(airport_code),
    destination_airport TEXT NOT NULL REFERENCES airports(airport_code),
    scheduled_departure TEXT NOT NULL,
    scheduled_hour INTEGER NOT NULL CHECK(scheduled_hour BETWEEN 0 AND 23),
    scheduled_departure_utc TEXT,
    departure_delay REAL, arrival_delay REAL,
    cancelled INTEGER NOT NULL CHECK(cancelled IN (0, 1)),
    diverted INTEGER NOT NULL CHECK(diverted IN (0, 1)),
    distance REAL CHECK(distance >= 0)
);
CREATE TABLE IF NOT EXISTS weather (
    airport_code TEXT NOT NULL REFERENCES airports(airport_code),
    observed_at_utc TEXT NOT NULL,
    temperature_f REAL, wind_speed_knots REAL CHECK(wind_speed_knots >= 0),
    precipitation_inches REAL CHECK(precipitation_inches >= 0),
    visibility_miles REAL CHECK(visibility_miles >= 0),
    PRIMARY KEY(airport_code, observed_at_utc)
);
CREATE INDEX IF NOT EXISTS idx_flights_route ON flights(origin_airport, destination_airport);
CREATE INDEX IF NOT EXISTS idx_flights_airline ON flights(airline_code);
CREATE INDEX IF NOT EXISTS idx_flights_date ON flights(flight_date);
CREATE INDEX IF NOT EXISTS idx_flights_hour ON flights(scheduled_hour);
CREATE INDEX IF NOT EXISTS idx_flights_destination ON flights(destination_airport);
CREATE INDEX IF NOT EXISTS idx_flights_weather ON flights(origin_airport, scheduled_departure_utc);
"""


def validate_positive_integer(value: int, name: str) -> None:
    """Reject noninteger user parameters, including bool, before performing any I/O."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def validate_file_path(path: Path, description: str) -> Path:
    """Require a regular input file, preserving useful filesystem exception categories."""
    try:
        path = Path(path)
    except TypeError as error:
        raise ValueError(f"{description} path must be a string or pathlib.Path") from error
    try:
        mode = path.stat().st_mode
    except FileNotFoundError as error:
        raise FileNotFoundError(f"Missing {description} file: {path}") from error
    except PermissionError as error:
        raise PermissionError(f"Cannot access {description} file {path}: {error}") from error
    if not stat.S_ISREG(mode):
        raise ValueError(f"Expected a regular {description} file, not a directory or device: {path}")
    return path


def get_connection(database_path: Path = DEFAULT_DATABASE, *, read_only: bool = False
                   ) -> sqlite3.Connection:
    """Open SQLite with foreign keys; read-only access never creates a missing source."""
    if not isinstance(read_only, bool):
        raise ValueError("read_only must be a boolean")
    try:
        path = Path(database_path)
    except TypeError as error:
        raise ValueError("SQLite database path must be a string or pathlib.Path") from error
    if read_only:
        validate_file_path(path, "SQLite database")
    elif path.exists() and path.is_dir():
        raise ValueError(f"SQLite database path is a directory: {path}")
    connection = None
    try:
        target = path.resolve().as_uri() + "?mode=ro" if read_only else path
        connection = sqlite3.connect(target, uri=read_only)
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA schema_version")  # Detect an invalid file header immediately.
        if read_only:
            connection.execute("PRAGMA query_only = ON")
        assert connection.execute("PRAGMA foreign_keys").fetchone()[0] == 1, "Foreign keys must be enabled"
        return connection
    except (sqlite3.Error, PermissionError) as error:
        if connection is not None:
            connection.close()
        raise type(error)(f"Cannot open SQLite database {path}: {error}") from error


def create_tables(connection: sqlite3.Connection) -> None:
    """Create the four related tables and indexes without replacing constraints."""
    if connection.in_transaction:
        raise ValueError("Create the SQLite schema before starting a data transaction")
    try:
        connection.executescript("BEGIN;\n" + SCHEMA + "\nCOMMIT;")
    except sqlite3.Error as error:
        connection.rollback()
        raise type(error)(f"Cannot create SQLite schema: {error}") from error


def create_database(database_path: Path = DEFAULT_DATABASE) -> Path:
    """Create the database and close its connection safely."""
    database_path = Path(database_path)
    database_path.parent.mkdir(parents=True, exist_ok=True)
    with closing(get_connection(database_path)) as connection:
        create_tables(connection)
    return database_path


def _read_csv(path: Path, required: list[str], chunksize: int | None = None
              ) -> pd.DataFrame | pd.io.parsers.TextFileReader:
    """Validate a CSV header before reading strings with explicit missing values."""
    path = validate_file_path(path, "CSV")
    if chunksize is not None:
        validate_positive_integer(chunksize, "chunksize")
    try:
        header = pd.read_csv(path, nrows=0, comment="#")
    except pd.errors.EmptyDataError as error:
        raise ValueError(f"Empty CSV file: {path}") from error
    except UnicodeError as error:
        raise ValueError(f"Cannot decode CSV header {path} as UTF-8: {error}") from error
    except pd.errors.ParserError as error:
        raise pd.errors.ParserError(f"Cannot parse CSV {path}: {error}") from error
    except PermissionError as error:
        raise PermissionError(f"Cannot read CSV {path}: {error}") from error
    missing = set(required) - set(header.columns)
    if missing:
        raise ValueError(f"{path.name}: missing required columns: {', '.join(sorted(missing))}")
    try:
        return pd.read_csv(path, dtype=str, keep_default_na=False, na_values=["", "M"],
                           comment="#", chunksize=chunksize)
    except pd.errors.ParserError as error:
        raise pd.errors.ParserError(f"Cannot parse CSV {path}: {error}") from error
    except UnicodeError as error:
        raise ValueError(f"Cannot decode CSV {path} as UTF-8: {error}") from error
    except PermissionError as error:
        raise PermissionError(f"Cannot read CSV {path}: {error}") from error


@contextmanager
def _csv_reader(path: Path, columns: list[str], chunksize: int
                ) -> Iterator[pd.io.parsers.TextFileReader]:
    """Close a chunk reader even on failure and contextualize deferred parser errors."""
    reader = _read_csv(path, columns, chunksize)
    assert isinstance(reader, pd.io.parsers.TextFileReader), "Chunked CSV input must return a reader"
    try:
        with reader:
            yield reader
    except pd.errors.ParserError as error:
        raise pd.errors.ParserError(f"Cannot parse CSV chunk in {path}: {error}") from error
    except UnicodeError as error:
        raise ValueError(f"Cannot decode CSV chunk in {path} as UTF-8: {error}") from error


def _numeric_column(frame: pd.DataFrame, column: str, path: Path) -> pd.Series:
    """Convert a CSV measurement with file/column context, allowing missing but not infinity."""
    try:
        result = pd.to_numeric(frame[column], errors="raise")
    except (ValueError, TypeError) as error:
        raise ValueError(f"{path}: invalid numeric data in column {column}: {error}") from error
    if result.isin([float("inf"), float("-inf")]).any():
        raise ValueError(f"{path}: column {column} contains infinite numeric values")
    return result


def _insert(connection: sqlite3.Connection, table: str, frame: pd.DataFrame) -> int:
    """Insert a validated internal frame using bound parameters and SQL constraints."""
    if frame.empty:
        raise ValueError(f"No rows to load into {table}")
    clean = frame.astype(object).where(pd.notna(frame), None)
    columns = ", ".join(clean.columns)
    placeholders = ", ".join("?" for _ in clean.columns)
    assert clean.columns.is_unique, "Internal insertion columns must be unique"
    try:
        connection.executemany(f"INSERT INTO {table} ({columns}) VALUES ({placeholders})",
                               clean.itertuples(index=False, name=None))
    except sqlite3.Error as error:
        raise type(error)(f"Cannot insert into {table}: {error}") from error
    return len(clean)


def load_airports(connection: sqlite3.Connection, path: Path) -> int:
    """Load IATA metadata; only the documented weather airports get timezones."""
    columns = ["IATA_CODE", "AIRPORT", "CITY", "STATE", "COUNTRY", "LATITUDE", "LONGITUDE"]
    frame = _read_csv(path, columns)[columns].copy()
    frame.columns = ["airport_code", "name", "city", "state", "country", "latitude", "longitude"]
    frame["code_system"] = "IATA"
    frame["timezone"] = frame.airport_code.map(STATION_TIMEZONES)
    for name in ["latitude", "longitude"]:
        frame[name] = _numeric_column(frame, name, path)
    with connection:
        return _insert(connection, "airports", frame)


def load_airlines(connection: sqlite3.Connection, path: Path) -> int:
    """Load the unique airline codes and their supplied names."""
    frame = _read_csv(path, ["IATA_CODE", "AIRLINE"])[["IATA_CODE", "AIRLINE"]].copy()
    frame.columns = ["airline_code", "name"]
    with connection:
        return _insert(connection, "airlines", frame)


def load_weather(connection: sqlite3.Connection, path: Path) -> int:
    """Load IEM UTC observations, preserving missing measurements as SQL NULL."""
    columns = ["station", "valid", "tmpf", "sknt", "p01i", "vsby"]
    frame = _read_csv(path, columns)[columns].copy()
    if not set(frame.station).issubset(STATION_TIMEZONES):
        raise ValueError("Weather contains stations without a documented timezone mapping")
    try:
        frame["valid"] = pd.to_datetime(frame.valid, utc=True, errors="raise", format="ISO8601").dt.strftime(
            "%Y-%m-%d %H:%M:%S"
        )
    except (ValueError, TypeError) as error:
        raise ValueError(f"{path}: invalid weather observation timestamp in column valid: {error}") from error
    for name in columns[2:]:
        frame[name] = _numeric_column(frame, name, path)
    # Exact repeated reports carry no extra information; conflicting reports fail the PK.
    frame = frame.drop_duplicates()
    frame.columns = ["airport_code", "observed_at_utc", "temperature_f", "wind_speed_knots",
                     "precipitation_inches", "visibility_miles"]
    with connection:
        return _insert(connection, "weather", frame)


def load_flights(connection: sqlite3.Connection, path: Path, chunksize: int = 100_000) -> int:
    """Stream flights; preserve BTS IDs explicitly when IATA metadata is unavailable."""
    validate_positive_integer(chunksize, "chunksize")
    source_columns = ["YEAR", "MONTH", "DAY", "AIRLINE", "FLIGHT_NUMBER", "ORIGIN_AIRPORT",
                      "DESTINATION_AIRPORT", "SCHEDULED_DEPARTURE", "DEPARTURE_DELAY",
                      "ARRIVAL_DELAY", "CANCELLED", "DIVERTED", "DISTANCE"]
    count = 0
    known_codes = {row[0] for row in connection.execute("SELECT airport_code FROM airports")}
    with connection, _csv_reader(path, source_columns, chunksize) as chunks:
        for raw in chunks:
            frame = raw[source_columns].copy()
            required_values = source_columns[:8] + ["CANCELLED", "DIVERTED"]
            if frame[required_values].isna().any().any():
                raise ValueError("Flights contain missing identifiers, dates, times or status flags")
            try:
                dates = pd.to_datetime(frame[["YEAR", "MONTH", "DAY"]].rename(
                    columns={"YEAR": "year", "MONTH": "month", "DAY": "day"}), errors="raise")
            except (ValueError, TypeError) as error:
                raise ValueError(f"{path}: invalid YEAR/MONTH/DAY: {error}") from error
            hhmm = _numeric_column(frame, "SCHEDULED_DEPARTURE", path)
            if ((hhmm % 1 != 0) | (hhmm < 0) | (hhmm > 2400)
                    | ((hhmm % 100) >= 60) | ((hhmm // 100 == 24) & (hhmm % 100 != 0))).any():
                raise ValueError("Invalid scheduled departure HHMM")
            flight_numbers = _numeric_column(frame, "FLIGHT_NUMBER", path)
            if ((flight_numbers % 1 != 0) | (flight_numbers <= 0)).any():
                raise ValueError("Flight numbers must be positive integers")
            local_departures = dates + pd.to_timedelta(hhmm // 100, unit="h") + pd.to_timedelta(
                hhmm % 100, unit="min"
            )
            output = pd.DataFrame({
                "flight_id": range(count + 1, count + len(frame) + 1),
                "flight_date": dates.dt.strftime("%Y-%m-%d").to_numpy(),
                "airline_code": frame.AIRLINE.to_numpy(),
                "flight_number": flight_numbers.to_numpy(),
                "origin_airport": frame.ORIGIN_AIRPORT.to_numpy(),
                "destination_airport": frame.DESTINATION_AIRPORT.to_numpy(),
                "scheduled_departure": local_departures.dt.strftime("%Y-%m-%d %H:%M:%S").to_numpy(),
                "scheduled_hour": local_departures.dt.hour.to_numpy(),
                "scheduled_departure_utc": pd.Series([None] * len(frame), dtype=object),
            })
            for code, timezone in STATION_TIMEZONES.items():
                selected = output.origin_airport.eq(code)
                # Ambiguous/nonexistent wall times have no defensible unique UTC instant.
                utc = pd.to_datetime(output.loc[selected, "scheduled_departure"]).dt.tz_localize(
                    timezone, ambiguous="NaT", nonexistent="NaT"
                ).dt.tz_convert("UTC")
                output.loc[selected, "scheduled_departure_utc"] = utc.dt.strftime("%Y-%m-%d %H:%M:%S")
            for target, source in [("departure_delay", "DEPARTURE_DELAY"),
                                   ("arrival_delay", "ARRIVAL_DELAY"), ("cancelled", "CANCELLED"),
                                   ("diverted", "DIVERTED"), ("distance", "DISTANCE")]:
                output[target] = _numeric_column(frame, source, path).to_numpy()
            assert output.flight_id.is_unique, "Generated flight IDs must be unique within a chunk"
            assert output.scheduled_hour.between(0, 23).all(), "Normalized departure hours must be 0-23"
            unknown = (set(frame.ORIGIN_AIRPORT) | set(frame.DESTINATION_AIRPORT)) - known_codes
            if any(not code.isdigit() for code in unknown):
                raise ValueError(f"Unknown non-BTS airport codes: {sorted(unknown)}")
            connection.executemany(
                "INSERT INTO airports (airport_code, code_system) VALUES (?, 'BTS_ID')",
                [(code,) for code in sorted(unknown)]
            )
            known_codes.update(unknown)
            count += _insert(connection, "flights", output)
    if count == 0:
        raise ValueError("Flights CSV contains no records")
    return count


def initialize_database(raw_dir: Path = PROJECT_ROOT / "data/raw",
                        database_path: Path = DEFAULT_DATABASE,
                        chunksize: int = 100_000) -> dict[str, int]:
    """Build a validated snapshot atomically, leaving an existing DB intact on failure.

    A repeat run rebuilds from source rather than appending, so input corrections and
    deletions are reflected without duplicate flights or weakened SQL constraints.
    """
    validate_positive_integer(chunksize, "chunksize")
    try:
        raw_dir, database_path = Path(raw_dir), Path(database_path)
    except TypeError as error:
        raise ValueError("raw_dir and database_path must be filesystem paths") from error
    if database_path.exists():
        validate_file_path(database_path, "SQLite database destination")
    for name in ["airports", "airlines", "flights", "weather"]:
        validate_file_path(raw_dir / f"{name}.csv", "CSV")
    database_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=database_path.parent, suffix=".tmp", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        with closing(get_connection(temporary)) as connection:
            create_tables(connection)
            load_airports(connection, raw_dir / "airports.csv")
            load_airlines(connection, raw_dir / "airlines.csv")
            load_weather(connection, raw_dir / "weather.csv")
            load_flights(connection, raw_dir / "flights.csv", chunksize)
            if connection.execute("PRAGMA foreign_key_check").fetchall():
                raise ValueError("Database has foreign key violations")
            if connection.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                raise ValueError("Database failed integrity check")
            counts = {table: connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                      for table in ["airports", "airlines", "flights", "weather"]}
        temporary.replace(database_path)
        return counts
    finally:
        temporary.unlink(missing_ok=True)


def main() -> None:
    """Initialize a database from CLI paths and print actual loaded row counts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=PROJECT_ROOT / "data/raw")
    parser.add_argument("--database", type=Path, default=DEFAULT_DATABASE)
    parser.add_argument("--chunksize", type=int, default=100_000)
    args = parser.parse_args()
    try:
        counts = initialize_database(args.raw_dir, args.database, args.chunksize)
    except (OSError, ValueError, sqlite3.Error) as error:
        parser.exit(1, f"Database initialization failed: {error}\n")
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
