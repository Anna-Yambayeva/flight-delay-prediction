"""Parameterized SQL aggregations using a consistent arrival-delay target."""

import argparse
from contextlib import closing
from pathlib import Path
import sqlite3
import sys

import pandas as pd

from src.database import DEFAULT_DATABASE, get_connection

ELIGIBLE = "f.cancelled = 0 AND f.diverted = 0 AND f.arrival_delay IS NOT NULL"
METRICS = """
COUNT(*) AS flight_count,
SUM(CASE WHEN f.arrival_delay > 15 THEN 1 ELSE 0 END) AS delayed_count,
AVG(f.arrival_delay) AS average_delay_minutes,
100.0 * SUM(CASE WHEN f.arrival_delay > 15 THEN 1 ELSE 0 END) / COUNT(*) AS delayed_pct
"""
WEATHER_JOIN = """
LEFT JOIN weather w ON w.airport_code = f.origin_airport
 AND w.observed_at_utc = (
    SELECT MAX(observed_at_utc) FROM weather
    WHERE airport_code = f.origin_airport
      AND observed_at_utc <= f.scheduled_departure_utc
      AND observed_at_utc >= datetime(f.scheduled_departure_utc, '-60 minutes')
 )
"""


def most_delay_prone_routes(connection: sqlite3.Connection,
                           min_flights: int = 100) -> pd.DataFrame:
    """Rank routes meeting a configurable sample threshold by delay percentage."""
    if not isinstance(min_flights, int) or min_flights < 1:
        raise ValueError("min_flights must be a positive integer")
    return pd.read_sql_query(f"""
        WITH route_metrics AS (
            SELECT f.origin_airport, f.destination_airport, {METRICS}
            FROM flights f
            WHERE {ELIGIBLE}
            GROUP BY f.origin_airport, f.destination_airport
            HAVING COUNT(*) >= ?
        )
        SELECT r.*, o.name AS origin_name, d.name AS destination_name
        FROM route_metrics r
        JOIN airports o ON o.airport_code = r.origin_airport
        JOIN airports d ON d.airport_code = r.destination_airport
        ORDER BY r.delayed_pct DESC, r.flight_count DESC, r.origin_airport, r.destination_airport
    """, connection, params=(min_flights,))


def peak_delay_hours(connection: sqlite3.Connection) -> pd.DataFrame:
    """Aggregate by scheduled origin-local departure hour, including DST wall time."""
    return pd.read_sql_query(f"""
        SELECT f.scheduled_hour, {METRICS}
        FROM flights f JOIN airports a ON a.airport_code = f.origin_airport
        WHERE {ELIGIBLE}
        GROUP BY f.scheduled_hour
        ORDER BY delayed_pct DESC, f.scheduled_hour
    """, connection)


def airline_performance(connection: sqlite3.Connection) -> pd.DataFrame:
    """Compare airline names and arrival-delay metrics over eligible flights."""
    return pd.read_sql_query(f"""
        WITH airline_metrics AS (
            SELECT f.airline_code, {METRICS}
            FROM flights f
            WHERE {ELIGIBLE}
            GROUP BY f.airline_code
        )
        SELECT m.*, a.name AS airline_name
        FROM airline_metrics m JOIN airlines a ON a.airline_code = m.airline_code
        ORDER BY m.delayed_pct DESC, m.airline_code
    """, connection)


def weather_and_delays(connection: sqlite3.Connection) -> pd.DataFrame:
    """Compare reported precipitation with delays using one prior report per flight.

    Missing precipitation remains its own group; unmatched weather is excluded and
    reported separately by weather_coverage. No observation after departure is used.
    """
    return pd.read_sql_query(f"""
        SELECT w.airport_code,
            CASE WHEN w.precipitation_inches IS NULL THEN 'unknown'
                 WHEN w.precipitation_inches > 0 THEN 'reported precipitation'
                 ELSE 'no reported precipitation' END AS precipitation_group,
            {METRICS}
        FROM flights f {WEATHER_JOIN}
        WHERE {ELIGIBLE} AND w.observed_at_utc IS NOT NULL
        GROUP BY w.airport_code, precipitation_group
        ORDER BY w.airport_code, precipitation_group
    """, connection)


def weather_coverage(connection: sqlite3.Connection) -> pd.DataFrame:
    """Count unmatched flights and verify one-to-zero-or-one weather join cardinality."""
    return pd.read_sql_query(f"""
        SELECT COUNT(*) AS eligible_flights,
               COUNT(DISTINCT f.flight_id) AS distinct_flights,
               COUNT(w.observed_at_utc) AS weather_matched_flights,
               COUNT(*) - COUNT(w.observed_at_utc) AS weather_unmatched_flights
        FROM flights f {WEATHER_JOIN}
        WHERE {ELIGIBLE}
    """, connection)


def main() -> None:
    """Run the Stage 1 SQL queries and show the first ten rows of each result."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=DEFAULT_DATABASE)
    parser.add_argument("--min-flights", type=int, default=100)
    args = parser.parse_args()
    if not args.database.is_file():
        parser.error(f"Database does not exist: {args.database}; run python -m src.database")
    with closing(get_connection(args.database)) as connection:
        queries = [
            ("Most delay-prone routes", most_delay_prone_routes, (args.min_flights,)),
            ("Peak delay hours", peak_delay_hours, ()),
            ("Airline performance", airline_performance, ()),
            ("Weather and delays", weather_and_delays, ()),
            ("Weather join coverage", weather_coverage, ()),
        ]
        for name, query, parameters in queries:
            print(f"\n{name}", flush=True)
            result = query(connection, *parameters)
            print(result.head(10).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
