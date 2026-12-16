"""Small synthetic fixtures test ingestion; production data is never synthesized."""

from contextlib import closing
from pathlib import Path
import os
import sqlite3
import subprocess
import sys

import pandas as pd
import pytest

from src.database import (create_database, get_connection, initialize_database,
                          load_airports, load_airlines, load_flights)
from src.queries import (WEATHER_JOIN, airline_performance, most_delay_prone_routes,
                         peak_delay_hours, weather_and_delays, weather_coverage)


@pytest.fixture
def raw_dir(tmp_path: Path) -> Path:
    """Write tiny input CSVs with known delay boundaries and excluded outcomes."""
    directory = tmp_path / "raw"
    directory.mkdir()
    pd.DataFrame([
        ["LAX", "Los Angeles", "Los Angeles", "CA", "USA", 33.94, -118.40],
        ["JFK", "John F Kennedy", "New York", "NY", "USA", 40.64, -73.78],
    ], columns=["IATA_CODE", "AIRPORT", "CITY", "STATE", "COUNTRY", "LATITUDE", "LONGITUDE"]
    ).to_csv(directory / "airports.csv", index=False)
    pd.DataFrame([["AA", "American"], ["UA", "United"]], columns=["IATA_CODE", "AIRLINE"]
                 ).to_csv(directory / "airlines.csv", index=False)
    flights = []
    for number, delay, cancelled, diverted, origin, destination, airline, scheduled in [
        (1, 16, 0, 0, "LAX", "JFK", "AA", "0010"),
        (2, 15, 0, 0, "LAX", "JFK", "AA", "0015"),
        (3, None, 1, 0, "LAX", "JFK", "AA", "0010"),
        (4, 50, 0, 1, "LAX", "JFK", "AA", "0010"),
        (5, 0, 0, 0, "JFK", "LAX", "UA", "0100"),
        (6, None, 0, 0, "LAX", "JFK", "UA", "0010"),
        (7, -5, 0, 0, "LAX", "JFK", "AA", "2400"),
    ]:
        flights.append([2015, 1, 1, airline, number, origin, destination, scheduled,
                        None, delay, cancelled, diverted, 2475])
    pd.DataFrame(flights, columns=["YEAR", "MONTH", "DAY", "AIRLINE", "FLIGHT_NUMBER",
        "ORIGIN_AIRPORT", "DESTINATION_AIRPORT", "SCHEDULED_DEPARTURE", "DEPARTURE_DELAY",
        "ARRIVAL_DELAY", "CANCELLED", "DIVERTED", "DISTANCE"]
    ).to_csv(directory / "flights.csv", index=False)
    pd.DataFrame([
        ["LAX", "2015-01-01 07:53", 50, 5, 0, 10],
        ["LAX", "2015-01-01 08:06", 51, 5, 0.01, 10],
        ["LAX", "2015-01-01 08:11", 52, 5, 0, 10],
        ["JFK", "2015-01-01 05:59", 30, 10, "M", 5],
    ], columns=["station", "valid", "tmpf", "sknt", "p01i", "vsby"]
    ).to_csv(directory / "weather.csv", index=False)
    return directory


def test_schema_and_integrity(raw_dir: Path, tmp_path: Path) -> None:
    """Check actual loads, enabled constraints, keys and preserved unknown targets."""
    path = tmp_path / "flights.db"
    assert initialize_database(raw_dir, path, chunksize=2) == {
        "airports": 2, "airlines": 2, "flights": 7, "weather": 4}
    with closing(get_connection(path)) as connection:
        assert connection.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        assert connection.execute("PRAGMA foreign_key_check").fetchall() == []
        assert connection.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert connection.execute("SELECT COUNT(*) FROM flights WHERE arrival_delay IS NULL").fetchone()[0] == 2
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute("INSERT INTO airlines VALUES ('AA', 'duplicate')")
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute("INSERT INTO weather VALUES ('BAD', '2015-01-01 00:00:00', NULL, NULL, NULL, NULL)")


def test_sql_aggregations(raw_dir: Path, tmp_path: Path) -> None:
    """Check exact target boundary, route threshold, hourly and airline aggregation."""
    path = tmp_path / "flights.db"
    initialize_database(raw_dir, path, chunksize=2)
    with closing(get_connection(path)) as connection:
        routes = most_delay_prone_routes(connection, min_flights=2)
        assert len(routes) == 1
        assert routes.iloc[0].flight_count == 3
        assert routes.iloc[0].delayed_count == 1
        assert routes.iloc[0].average_delay_minutes == pytest.approx(26 / 3)
        assert routes.iloc[0].delayed_pct == pytest.approx(100 / 3)
        assert peak_delay_hours(connection).flight_count.sum() == 4
        assert airline_performance(connection).flight_count.sum() == 4
        assert most_delay_prone_routes(connection, 4).empty
        with pytest.raises(ValueError, match="positive integer"):
            most_delay_prone_routes(connection, 0)


def test_weather_timing_cardinality_and_coverage(raw_dir: Path, tmp_path: Path) -> None:
    """Select the latest prior observation once, with missing weather reported honestly."""
    path = tmp_path / "flights.db"
    initialize_database(raw_dir, path)
    with closing(get_connection(path)) as connection:
        result = weather_coverage(connection).iloc[0]
        assert result.eligible_flights == result.distinct_flights == 4
        assert result.weather_matched_flights == 3
        assert result.weather_unmatched_flights == 1
        assert weather_and_delays(connection).flight_count.sum() == 3
        chosen = connection.execute(
            f"SELECT w.observed_at_utc FROM flights f {WEATHER_JOIN} WHERE f.flight_id = 1"
        ).fetchone()[0]
        assert chosen == "2015-01-01 08:06:00"
        assert connection.execute(
            "SELECT scheduled_departure, scheduled_departure_utc FROM flights WHERE flight_id = 7"
        ).fetchone() == ("2015-01-02 00:00:00", "2015-01-02 08:00:00")


def test_repeated_initialization(raw_dir: Path, tmp_path: Path) -> None:
    """Repeat the complete ingestion without increasing any table's row count."""
    path = tmp_path / "flights.db"
    first = initialize_database(raw_dir, path)
    assert initialize_database(raw_dir, path, chunksize=1) == first


def test_query_cli_supports_unicode_names(raw_dir: Path, tmp_path: Path) -> None:
    """Print real-world accented airport names even in a legacy Windows code page."""
    airports = pd.read_csv(raw_dir / "airports.csv")
    airports.loc[0, "AIRPORT"] = "Jos\u00e9 Airport"
    airports.to_csv(raw_dir / "airports.csv", index=False)
    path = tmp_path / "flights.db"
    initialize_database(raw_dir, path)
    result = subprocess.run(
        [sys.executable, "-m", "src.queries", "--database", str(path), "--min-flights", "1"],
        cwd=Path(__file__).resolve().parents[1],
        env={**os.environ, "PYTHONIOENCODING": "cp1251"}, capture_output=True, check=True
    )
    output = result.stdout.decode("utf-8")
    assert "Jos\u00e9 Airport" in output
    assert "Weather join coverage" in output


@pytest.mark.parametrize("problem", ["missing_file", "missing_column", "invalid_time",
    "invalid_date", "invalid_airline", "invalid_airport", "invalid_flight_number",
    "empty_flights", "conflicting_weather"])
def test_invalid_inputs_preserve_existing_database(raw_dir: Path, tmp_path: Path, problem: str) -> None:
    """Fail clearly without publishing partial data over a valid existing snapshot."""
    path = tmp_path / "flights.db"
    initialize_database(raw_dir, path)
    before = path.read_bytes()
    flights_path = raw_dir / "flights.csv"
    frame = pd.read_csv(flights_path, dtype=str)
    if problem == "missing_file":
        flights_path.unlink()
    elif problem == "missing_column":
        frame.drop(columns="ARRIVAL_DELAY").to_csv(flights_path, index=False)
    elif problem == "empty_flights":
        frame.iloc[:0].to_csv(flights_path, index=False)
    elif problem == "conflicting_weather":
        weather = pd.read_csv(raw_dir / "weather.csv")
        duplicate = weather.iloc[[0]].copy()
        duplicate["tmpf"] = 999
        pd.concat([weather, duplicate]).to_csv(raw_dir / "weather.csv", index=False)
    else:
        column, value = {"invalid_time": ("SCHEDULED_DEPARTURE", "1260"),
            "invalid_date": ("MONTH", "13"), "invalid_airline": ("AIRLINE", "ZZ"),
            "invalid_airport": ("ORIGIN_AIRPORT", "BAD"),
            "invalid_flight_number": ("FLIGHT_NUMBER", "1.5")}[problem]
        frame.loc[6, column] = value
        frame.to_csv(flights_path, index=False)
    with pytest.raises((ValueError, FileNotFoundError, sqlite3.IntegrityError)):
        initialize_database(raw_dir, path, chunksize=2)
    assert path.read_bytes() == before
    assert not list(tmp_path.glob("*.tmp"))


def test_numeric_bts_airports_are_preserved(raw_dir: Path, tmp_path: Path) -> None:
    """Preserve observed numeric identifiers with explicit missing metadata."""
    frame = pd.read_csv(raw_dir / "flights.csv", dtype=str)
    frame.loc[0, "ORIGIN_AIRPORT"] = "12892"
    frame.to_csv(raw_dir / "flights.csv", index=False)
    path = tmp_path / "flights.db"
    initialize_database(raw_dir, path)
    with closing(get_connection(path)) as connection:
        assert connection.execute("SELECT code_system, name FROM airports WHERE airport_code='12892'").fetchone() == ("BTS_ID", None)
        assert connection.execute("SELECT COUNT(*) FROM flights").fetchone()[0] == 7


def test_load_flights_rolls_back_all_chunks(raw_dir: Path, tmp_path: Path) -> None:
    """A late chunk failure rolls back prior flight chunks and numeric references."""
    path = create_database(tmp_path / "rollback.db")
    frame = pd.read_csv(raw_dir / "flights.csv", dtype=str)
    frame.loc[0, "ORIGIN_AIRPORT"] = "12892"
    frame.loc[6, "AIRLINE"] = "ZZ"
    frame.to_csv(raw_dir / "flights.csv", index=False)
    with closing(get_connection(path)) as connection:
        load_airports(connection, raw_dir / "airports.csv")
        load_airlines(connection, raw_dir / "airlines.csv")
        with pytest.raises(sqlite3.IntegrityError):
            load_flights(connection, raw_dir / "flights.csv", chunksize=2)
        assert connection.execute("SELECT COUNT(*) FROM flights").fetchone()[0] == 0
        assert connection.execute("SELECT COUNT(*) FROM airports").fetchone()[0] == 2


@pytest.mark.parametrize("day,month,hour", [(8, 3, "0230"), (1, 11, "0130")])
def test_dst_wall_time_is_not_guessed(raw_dir: Path, tmp_path: Path, day: int, month: int,
                                    hour: str) -> None:
    """Leave nonexistent or ambiguous Los Angeles departure instants unmatched."""
    frame = pd.read_csv(raw_dir / "flights.csv", dtype=str).iloc[[0]].copy()
    frame["MONTH"], frame["DAY"], frame["SCHEDULED_DEPARTURE"] = str(month), str(day), hour
    frame.to_csv(raw_dir / "flights.csv", index=False)
    path = tmp_path / "flights.db"
    initialize_database(raw_dir, path)
    with closing(get_connection(path)) as connection:
        assert connection.execute("SELECT scheduled_departure_utc FROM flights").fetchone()[0] is None
