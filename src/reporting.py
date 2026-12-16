"""Full-cohort report extensions without changing ingestion or prediction inputs."""

from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd

from src.database import get_connection, validate_file_path, validate_positive_integer
from src.processing import (DataProcessor, WEATHER_COLUMNS, _require_columns,
                            _require_numeric, delay_summary)

DELAY_REASONS = ["AIR_SYSTEM_DELAY", "SECURITY_DELAY", "AIRLINE_DELAY",
                 "LATE_AIRCRAFT_DELAY", "WEATHER_DELAY"]
REASON_KEYS = ["YEAR", "MONTH", "DAY", "AIRLINE", "FLIGHT_NUMBER", "ORIGIN_AIRPORT",
               "DESTINATION_AIRPORT", "ARRIVAL_DELAY", "CANCELLED", "DIVERTED"]
WEATHER_UNITS = {"precipitation_inches": "inches over previous hour", "visibility_miles": "statute miles",
                 "temperature_f": "degrees Fahrenheit", "wind_speed_knots": "knots"}


def airline_boxplot_statistics(processor: DataProcessor) -> pd.DataFrame:
    """Compute exact full-cohort quartiles and Tukey whiskers without dropping outliers.

    Only two columns of the existing cleaned dataset are read. Counts beyond 1.5 IQR
    fences are reported even when individual outlier markers are hidden in the chart.
    No sampling or source data mutation occurs.
    """
    frame = pd.read_parquet(processor.output_dir / "cleaned", columns=["airline_code", "arrival_delay"])
    _require_columns(frame, ["airline_code", "arrival_delay"], nonempty=True)
    _require_numeric(frame, ["arrival_delay"])
    if frame.isna().any().any():
        raise ValueError("Airline boxplot statistics require known airlines and arrival delays")
    rows = []
    for airline, group in frame.groupby("airline_code", observed=True, sort=True):
        values = group.arrival_delay
        q1, median, q3 = values.quantile([.25, .5, .75])
        iqr = q3 - q1
        inliers = values.between(q1 - 1.5 * iqr, q3 + 1.5 * iqr)
        rows.append({"airline_code": airline, "flight_count": len(values), "q1": q1,
            "median": median, "q3": q3, "whislo": values.loc[inliers].min(),
            "whishi": values.loc[inliers].max(), "min": values.min(), "max": values.max(),
            "outside_whiskers_count": int((~inliers).sum())})
    return pd.DataFrame(rows)


def source_inventory(processor: DataProcessor) -> dict[str, pd.DataFrame]:
    """Read small source inventories and reference names through a read-only connection."""
    with closing(get_connection(processor.database_path, read_only=True)) as connection:
        counts = pd.DataFrame([
            {"table": name, "row_count": connection.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0],
             "column_count": len(connection.execute(f"PRAGMA table_info({name})").fetchall())}
            for name in ["flights", "airports", "airlines", "weather"]
        ])
        outcomes = pd.read_sql_query("""
            SELECT cancelled, diverted, COUNT(*) AS flight_count,
                   COUNT(arrival_delay) AS known_arrival_delay_count
            FROM flights GROUP BY cancelled, diverted
        """, connection)
        airlines = pd.read_sql_query("SELECT airline_code, name FROM airlines", connection)
        airports = pd.read_sql_query("SELECT airport_code, name, city FROM airports WHERE code_system='IATA'",
                                    connection)
    return {"source_counts": counts, "source_outcomes": outcomes,
            "airline_names": airlines, "airport_names": airports}


def weather_categories(frame: pd.DataFrame) -> dict[str, pd.Series]:
    """Apply fixed exploratory bins to cleaned measurements; preserve missing categories."""
    _require_numeric(frame, WEATHER_COLUMNS)
    definitions = {
        "precipitation_inches": ([-np.inf, 0, np.inf], ["No precipitation (=0)", "Precipitation (>0)"], True),
        "visibility_miles": ([-np.inf, 3, np.inf], ["Low (<3 mi)", "Normal proxy (>=3 mi)"], False),
        "temperature_f": ([-np.inf, 32, 86, np.inf], ["Below freezing (<32 F)", "32 to <86 F", "Hot (>=86 F)"], False),
        "wind_speed_knots": ([-np.inf, 10, 20, np.inf], ["<10 kt", "10 to <20 kt", ">=20 kt"], False),
    }
    return {name: pd.cut(frame[name], bins=bins, labels=labels, right=right).cat.add_categories(
        ["Unknown measurement"]).fillna("Unknown measurement")
        for name, (bins, labels, right) in definitions.items()}


def extended_eda_tables(processor: DataProcessor) -> dict[str, pd.DataFrame]:
    """Use all persisted eligible rows, projecting only columns needed by extra analyses."""
    columns = ["origin_airport", "destination_airport", "arrival_delay", "is_delayed",
               "airport_identifier_unresolved", "weather_available", *WEATHER_COLUMNS]
    frame = pd.read_parquet(processor.output_dir / "cleaned", columns=columns)
    _require_columns(frame, columns, nonempty=True)
    identified = frame.loc[~frame.airport_identifier_unresolved]
    tables = {f"delay_by_{name}": delay_summary(identified, name)
              for name in ["origin_airport", "destination_airport"]}
    del identified
    matched = frame.loc[frame.weather_available & frame.origin_airport.isin(["ATL", "JFK", "LAX"])].copy()
    del frame
    parts = []
    categories = weather_categories(matched)
    for name, category in categories.items():
        grouped = matched.assign(weather_category=category)
        for airport in ["ALL matched airports", "ATL", "JFK", "LAX"]:
            subset = grouped if airport == "ALL matched airports" else grouped.loc[grouped.origin_airport.eq(airport)]
            summary = delay_summary(subset, "weather_category")
            summary.insert(0, "airport", airport)
            summary.insert(0, "weather_variable", name)
            summary["unit"] = WEATHER_UNITS[name]
            parts.append(summary)
    tables["weather_comparisons"] = pd.concat(parts, ignore_index=True)
    tables["weather_report_reuse"] = pd.DataFrame({
        "metric": ["Matched eligible flights", "Distinct station/time reports used"],
        "count": [len(matched), pd.read_parquet(processor.output_dir / "cleaned",
                  columns=["origin_airport", "observed_at_utc"]).dropna().drop_duplicates().shape[0]],
    })
    return tables


def _verify_source_chunk(raw: pd.DataFrame, stored: pd.DataFrame, path: Path) -> None:
    """Check original row-number correspondence before attaching omitted cause fields."""
    if len(raw) != len(stored) or not np.array_equal(raw.index.to_numpy() + 1, stored.flight_id.to_numpy()):
        raise ValueError(f"Raw CSV rows no longer align with SQLite flight IDs: {path}")
    dates = pd.to_datetime(raw[["YEAR", "MONTH", "DAY"]].rename(
        columns={"YEAR": "year", "MONTH": "month", "DAY": "day"}), errors="raise").dt.strftime("%Y-%m-%d")
    comparisons = [(dates, stored.flight_date)]
    comparisons.extend((raw[source], stored[target]) for source, target in [
        ("AIRLINE", "airline_code"), ("ORIGIN_AIRPORT", "origin_airport"),
        ("DESTINATION_AIRPORT", "destination_airport")])
    comparisons.extend((pd.to_numeric(raw[source], errors="raise"), stored[target]) for source, target in [
        ("FLIGHT_NUMBER", "flight_number"), ("ARRIVAL_DELAY", "arrival_delay"),
        ("CANCELLED", "cancelled"), ("DIVERTED", "diverted")])
    for original, database in comparisons:
        original, database = original.reset_index(drop=True), database.reset_index(drop=True)
        if not (original.eq(database).fillna(False) | (original.isna() & database.isna())).all():
            raise ValueError(f"Raw CSV flight identity/outcome differs from SQLite: {path}")


def delay_reason_tables(processor: DataProcessor, raw_flights: Path,
                        chunksize: int = 100_000) -> dict[str, pd.DataFrame]:
    """Stream original causes and summarize observed minutes without replacing missing with zero.

    Source coverage covers every raw flight. Cause summaries use the exact cleaned
    eligible cohort with arrival_delay >15; flight IDs are one-based source row numbers.
    Every chunk is checked against SQLite keys/outcomes before those IDs are used.
    """
    validate_positive_integer(chunksize, "chunksize")
    path = validate_file_path(raw_flights, "raw flights CSV")
    header = pd.read_csv(path, nrows=0)
    missing_keys = set(REASON_KEYS) - set(header.columns)
    if missing_keys:
        raise ValueError(f"Raw flights CSV is missing alignment columns: {sorted(missing_keys)}")
    present = [name for name in DELAY_REASONS if name in header]
    availability = pd.DataFrame({"reason": DELAY_REASONS, "available_in_raw_csv": [name in present for name in DELAY_REASONS]})
    if not present:
        return {"reason_availability": availability, "reason_coverage": pd.DataFrame(),
                "reason_summary": pd.DataFrame(), "reason_source_missingness": pd.DataFrame()}
    clean_ids = pd.read_parquet(processor.output_dir / "cleaned", columns=["flight_id"]).flight_id
    totals = {name: dict(recorded=0, positive=0, zero=0, minutes=0.0, positive_minutes=0.0,
                         source_missing=0) for name in present}
    coverage: dict[str, np.ndarray] = {}
    delayed_count = 0
    row_count = 0
    with closing(get_connection(processor.database_path, read_only=True)) as connection:
        source_count = connection.execute("SELECT COUNT(*) FROM flights").fetchone()[0]
        if clean_ids.isna().any() or not clean_ids.is_unique or not clean_ids.between(1, source_count).all():
            raise ValueError("Cleaned flight IDs are invalid for source alignment")
        eligible_mask = np.zeros(source_count + 1, dtype=bool)
        eligible_mask[clean_ids.to_numpy(dtype=np.int64)] = True
        del clean_ids
        with pd.read_csv(path, usecols=REASON_KEYS + present, dtype=str, chunksize=chunksize) as reader:
            for raw in reader:
                first, last = row_count + 1, row_count + len(raw)
                stored = pd.read_sql_query("""
                    SELECT flight_id, flight_date, airline_code, flight_number, origin_airport,
                           destination_airport, arrival_delay, cancelled, diverted
                    FROM flights WHERE flight_id BETWEEN ? AND ? ORDER BY flight_id
                """, connection, params=(first, last))
                _verify_source_chunk(raw, stored, path)
                reason_values = raw[present].apply(pd.to_numeric, errors="raise")
                if (reason_values.lt(0) | reason_values.isin([np.inf, -np.inf])).any().any():
                    raise ValueError("Recorded delay-cause minutes must be finite and nonnegative")
                delay = pd.to_numeric(raw.ARRIVAL_DELAY, errors="raise")
                cancelled = pd.to_numeric(raw.CANCELLED, errors="raise").eq(1)
                diverted = pd.to_numeric(raw.DIVERTED, errors="raise").eq(1)
                cohort = pd.Series(np.select([cancelled, diverted, delay.isna(), delay.lt(15), delay.eq(15)],
                    ["Cancelled", "Diverted (not cancelled)", "Unknown arrival delay", "Arrival delay <15 min", "Arrival delay =15 min"],
                    default="Arrival delay >15 min"), index=raw.index)
                metrics = pd.DataFrame({"cohort": cohort, "flight_count": 1,
                    "any_reason_recorded": reason_values.notna().any(axis=1).astype(int),
                    "all_available_reasons_recorded": reason_values.notna().all(axis=1).astype(int),
                    "any_positive_reason": reason_values.gt(0).any(axis=1).astype(int)})
                for name, values in metrics.groupby("cohort", observed=True).sum().iterrows():
                    coverage[name] = coverage.get(name, np.zeros(4, dtype=np.int64)) + values.to_numpy(dtype=np.int64)
                selected = eligible_mask[np.arange(first, last + 1)] & delay.gt(15).to_numpy()
                delayed_count += int(selected.sum())
                selected_reasons = reason_values.loc[selected]
                for name in present:
                    values = selected_reasons[name]
                    total = totals[name]
                    total["recorded"] += int(values.notna().sum())
                    total["positive"] += int(values.gt(0).sum())
                    total["zero"] += int(values.eq(0).sum())
                    total["minutes"] += float(values.sum())
                    total["positive_minutes"] += float(values.loc[values.gt(0)].sum())
                    total["source_missing"] += int(reason_values[name].isna().sum())
                row_count = last
        if row_count != source_count:
            raise ValueError(f"Raw CSV row count differs from SQLite: {row_count} != {source_count}")
    rows, missingness = [], []
    for name, total in totals.items():
        recorded, positive = total["recorded"], total["positive"]
        rows.append({"reason": name, "eligible_delayed_flights": delayed_count,
            "recorded_count": recorded, "missing_count": delayed_count - recorded,
            "zero_count": total["zero"], "positive_count": positive,
            "positive_pct_of_delayed": 100 * positive / delayed_count if delayed_count else np.nan,
            "total_recorded_minutes": total["minutes"] if recorded else np.nan,
            "mean_recorded_minutes": total["minutes"] / recorded if recorded else np.nan,
            "mean_positive_minutes": total["positive_minutes"] / positive if positive else np.nan})
        missingness.append({"reason": name, "source_rows": row_count, "missing_count": total["source_missing"],
                            "missing_pct": 100 * total["source_missing"] / row_count if row_count else np.nan})
    covered = pd.DataFrame.from_dict(coverage, orient="index", columns=["flight_count", "any_reason_recorded",
        "all_available_reasons_recorded", "any_positive_reason"]).rename_axis("source_cohort").reset_index()
    covered["no_reason_recorded"] = covered.flight_count - covered.any_reason_recorded
    covered["any_reason_recorded_pct"] = 100 * covered.any_reason_recorded / covered.flight_count
    summary = pd.DataFrame(rows)
    denominator = summary.total_recorded_minutes.sum(min_count=1)
    summary["share_of_recorded_minutes_pct"] = 100 * summary.total_recorded_minutes / denominator if denominator > 0 else np.nan
    return {"reason_availability": availability, "reason_coverage": covered, "reason_summary": summary,
            "reason_source_missingness": pd.DataFrame(missingness)}
