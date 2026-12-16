"""Regression checks for invalid inputs, invariant failures and safe publication."""

from contextlib import closing
import json
from pathlib import Path
import sqlite3
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from src.database import (create_tables, get_connection, initialize_database,
                          load_airports, load_airlines, load_flights)
from src.processing import DataProcessor, PREDICTION_FEATURES, WEATHER_COLUMNS
from tests.test_database import raw_dir
from tests.test_processing import processor, joined


def test_required_target_matrix(processor: DataProcessor) -> None:
    """Exercise every requested target boundary, retaining an unknown outcome."""
    frame = pd.DataFrame({"arrival_delay": [-5, 0, 15, 15.01, 35, np.nan],
                          "cancelled": [0] * 6, "diverted": [0] * 6})
    target = processor.create_target(frame).is_delayed
    assert target.iloc[:5].tolist() == [0, 0, 0, 1, 1]
    assert pd.isna(target.iloc[5])


@pytest.mark.parametrize("method", ["correct_data_types", "handle_missing_values", "create_target",
                                    "merge_weather", "engineer_features", "create_eda_tables"])
def test_invalid_frame_type(processor: DataProcessor, method: str) -> None:
    """Public transformation entry points explain invalid frame types."""
    with pytest.raises(ValueError, match="pandas DataFrame"):
        getattr(processor, method)(None)


@pytest.mark.parametrize("method,column", [("handle_missing_values", "distance"),
    ("create_target", "arrival_delay"), ("engineer_features", "flight_date")])
def test_required_columns(processor: DataProcessor, method: str, column: str) -> None:
    """Previously unchecked operations fail before ambiguous Pandas accessor errors."""
    with pytest.raises(ValueError, match=column):
        getattr(processor, method)(pd.DataFrame({"unrelated": [1]}))


@pytest.mark.parametrize("value", [0, -1, True, 1.5, "10", None])
def test_invalid_chunk_parameters(tmp_path: Path, value: object) -> None:
    """Reject invalid chunk sizes before any filesystem or database operations."""
    with pytest.raises(ValueError, match="chunksize must be a positive integer"):
        DataProcessor(chunksize=value)
    with pytest.raises(ValueError, match="chunksize must be a positive integer"):
        initialize_database(tmp_path / "absent", tmp_path / "new.db", chunksize=value)
    assert not (tmp_path / "new.db").exists()


def test_invalid_configuration(processor: DataProcessor) -> None:
    """Validate route thresholds, filesystem path types and boolean switches."""
    with pytest.raises(ValueError, match="min_route_flights"):
        DataProcessor(min_route_flights=True)
    with pytest.raises(ValueError, match="filesystem paths"):
        DataProcessor(database_path=None)
    with pytest.raises(ValueError, match="boolean"):
        processor.process(reuse_existing="yes")
    with pytest.raises(ValueError, match="boolean"):
        get_connection(processor.database_path, read_only="yes")


def test_invalid_numeric_and_binary_columns(processor: DataProcessor) -> None:
    """Do not silently classify textual, infinite or invalid status values."""
    frame = pd.DataFrame({"arrival_delay": ["35"], "cancelled": [0], "diverted": [0]})
    with pytest.raises(ValueError, match="arrival_delay.*finite numeric"):
        processor.create_target(frame)
    frame["arrival_delay"] = np.inf
    with pytest.raises(ValueError, match="finite numeric"):
        processor.create_target(frame)
    frame["arrival_delay"], frame["cancelled"] = 35, 2
    with pytest.raises(ValueError, match="cancelled.*only 0, 1"):
        processor.create_target(frame)
    with pytest.raises(ValueError, match="column names must be unique"):
        processor.handle_missing_values(pd.DataFrame([[1, 2]], columns=["distance", "distance"]))


def test_empty_required_and_optional_frames(processor: DataProcessor, joined: pd.DataFrame) -> None:
    """Mandatory merge/EDA inputs fail; empty filtered transformation chunks remain valid."""
    with pytest.raises(ValueError, match="must not be empty"):
        processor.merge_weather(joined[["flight_id", "scheduled_departure_utc"]].iloc[:0])
    featured = processor.engineer_features(processor.handle_anomalies(joined))
    with pytest.raises(ValueError, match="No eligible flights"):
        processor.create_eda_tables(processor.create_target(featured).iloc[:0])
    assert processor.engineer_features(featured.iloc[:0]).empty


@pytest.mark.parametrize("kind", ["missing", "directory", "corrupt", "schema"])
def test_invalid_database(tmp_path: Path, kind: str) -> None:
    """Read-only processing never creates a missing DB or accepts a corrupt/schema-less file."""
    path = tmp_path / "source.db"
    expected = FileNotFoundError
    if kind == "directory":
        path.mkdir()
        expected = ValueError
    elif kind == "corrupt":
        path.write_bytes(b"not a SQLite database")
        expected = sqlite3.DatabaseError
    elif kind == "schema":
        sqlite3.connect(path).close()
        expected = sqlite3.OperationalError
    output = tmp_path / "output"
    with pytest.raises(expected):
        DataProcessor(path, output).process()
    assert not output.exists()
    if kind == "missing":
        assert not path.exists()


def test_schema_creation_rolls_back_partial_ddl(tmp_path: Path) -> None:
    """An incompatible existing table cannot leave half of the new schema committed."""
    with closing(get_connection(tmp_path / "schema.db")) as connection:
        connection.execute("CREATE TABLE flights (wrong_column TEXT)")
        with pytest.raises(sqlite3.OperationalError, match="Cannot create SQLite schema") as caught:
            create_tables(connection)
        assert isinstance(caught.value.__cause__, sqlite3.OperationalError)
        tables = connection.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        assert tables == [("flights",)]
        assert not connection.in_transaction


def test_schema_rejects_missing_primary_key(processor: DataProcessor) -> None:
    """Matching column names alone cannot establish join uniqueness."""
    with closing(get_connection(processor.database_path)) as connection:
        connection.execute("ALTER TABLE weather RENAME TO old_weather")
        connection.execute("CREATE TABLE weather AS SELECT * FROM old_weather")
    with pytest.raises(sqlite3.OperationalError, match="weather.*primary key"):
        list(processor.load_data())


@pytest.mark.parametrize("kind", ["empty", "malformed", "encoding", "numeric", "infinity", "timestamp"])
def test_csv_failures_preserve_database(raw_dir: Path, tmp_path: Path, kind: str) -> None:
    """Explain CSV failures and preserve the published snapshot byte for byte."""
    path = tmp_path / "source.db"
    initialize_database(raw_dir, path)
    before = path.read_bytes()
    csv = raw_dir / "weather.csv"
    expected, message = ValueError, "weather.csv"
    if kind == "empty":
        csv.write_text("", encoding="utf-8")
    elif kind == "malformed":
        csv.write_text('station,valid,tmpf,sknt,p01i,vsby\n"unfinished', encoding="utf-8")
        expected = pd.errors.ParserError
    elif kind == "encoding":
        csv.write_bytes(b"\xff\xfe\x80")
    else:
        data = pd.read_csv(csv)
        column, value = {"numeric": ("tmpf", "bad"), "infinity": ("tmpf", "inf"),
                         "timestamp": ("valid", "invalid-date")}[kind]
        data[column] = data[column].astype(object)
        data.loc[0, column] = value
        data.to_csv(csv, index=False)
    with pytest.raises(expected, match=message):
        initialize_database(raw_dir, path)
    assert path.read_bytes() == before
    assert list(tmp_path.glob("*.tmp")) == []


def test_csv_permission_error_has_context(raw_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Simulate OS access denial portably instead of relying on platform chmod behavior."""
    def denied(*args: object, **kwargs: object) -> None:
        """Simulate an OS denial while opening a source CSV file."""
        raise PermissionError("access denied by fixture")

    monkeypatch.setattr(pd, "read_csv", denied)
    with pytest.raises(PermissionError, match="Cannot read CSV.*airports.csv") as caught:
        initialize_database(raw_dir, tmp_path / "source.db")
    assert isinstance(caught.value.__cause__, PermissionError)
    assert not (tmp_path / "source.db").exists()


@pytest.mark.parametrize("kind", ["duplicate", "future", "stale", "bad_timestamp"])
def test_bad_weather_merge(processor: DataProcessor, monkeypatch: pytest.MonkeyPatch, kind: str) -> None:
    """Reject duplicated SQL reports and observations outside the documented window."""
    raw = pd.concat(list(processor.load_data()), ignore_index=True).iloc[[0]]
    timestamp = {"duplicate": "2015-01-01 08:06", "future": "2015-01-01 08:11",
                 "stale": "2015-01-01 07:09", "bad_timestamp": "invalid"}[kind]
    weather = pd.DataFrame({"flight_id": [1], "observed_at_utc": [timestamp],
                            **{name: [0.0] for name in WEATHER_COLUMNS}})
    if kind == "duplicate":
        weather = pd.concat([weather, weather], ignore_index=True)
    monkeypatch.setattr(processor, "_read_sql", lambda *args, **kwargs: weather)
    with pytest.raises(ValueError, match="at most one|time window|invalid observation") as caught:
        processor.merge_weather(raw)
    if kind == "duplicate":
        assert isinstance(caught.value.__cause__, pd.errors.MergeError)


def test_sql_error_chaining(processor: DataProcessor, monkeypatch: pytest.MonkeyPatch) -> None:
    """Expose a stable SQLite exception with the original Pandas failure attached."""
    def failed_query(*args: object, **kwargs: object) -> None:
        """Simulate a Pandas-wrapped database error for exception-chaining checks."""
        raise pd.errors.DatabaseError("simulated query failure")

    monkeypatch.setattr(pd, "read_sql_query", failed_query)
    with pytest.raises(sqlite3.DatabaseError, match="Cannot query SQLite") as caught:
        processor._read_sql("SELECT 1")
    assert isinstance(caught.value.__cause__, pd.errors.DatabaseError)


@pytest.mark.parametrize("kind", ["negative", "fraction", "removal", "chain", "final"])
def test_cleaning_audit_corruption(kind: str) -> None:
    """Audit validation rejects impossible counts, broken continuity and final totals."""
    audit = pd.DataFrame({"stage": ["duplicates", "eligible"], "before_rows": [7, 6],
                          "removed_rows": [1, 2], "after_rows": [6, 4]})
    eligible = 4
    if kind == "negative":
        audit.loc[0, "removed_rows"] = -1
    elif kind == "fraction":
        audit["removed_rows"] = [0.5, 2]
    elif kind == "removal":
        audit.loc[0, "after_rows"] = 5
    elif kind == "chain":
        audit.loc[1, ["before_rows", "after_rows"]] = [5, 3]
        eligible = 3
    else:
        eligible = 3
    with pytest.raises(ValueError, match="Cleaning audit"):
        DataProcessor.validate_cleaning_audit(audit, eligible)


@pytest.mark.parametrize("empty", [True, False])
def test_no_eligible_records_preserves_snapshot(processor: DataProcessor, monkeypatch: pytest.MonkeyPatch,
                                               empty: bool) -> None:
    """Failure with no source rows or no eligible rows keeps previous artifacts intact."""
    processor.process()
    before = (processor.output_dir / "manifest.json").read_bytes()
    raw = pd.concat(list(processor.load_data()), ignore_index=True)
    raw["cancelled"] = 1
    monkeypatch.setattr(processor, "load_data", lambda: iter([] if empty else [raw]))
    with pytest.raises(ValueError, match="No input or eligible flights"):
        processor.process()
    assert (processor.output_dir / "manifest.json").read_bytes() == before
    assert not list(processor.output_dir.parent.glob(".stage2-staging-*"))


def test_artifact_write_failure_preserves_snapshot(processor: DataProcessor, monkeypatch: pytest.MonkeyPatch) -> None:
    """A failed Parquet write cannot destroy the previous complete output or source DB."""
    processor.process()
    before = {path.relative_to(processor.output_dir): path.read_bytes()
              for path in processor.output_dir.rglob("*") if path.is_file()}
    source = processor.database_path.read_bytes()

    def denied(*args: object, **kwargs: object) -> None:
        """Reject a staged Parquet write to verify preservation of published artifacts."""
        raise PermissionError("simulated Parquet write denial")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", denied)
    with pytest.raises(PermissionError, match="Parquet write denial"):
        processor.process()
    after = {path.relative_to(processor.output_dir): path.read_bytes()
             for path in processor.output_dir.rglob("*") if path.is_file()}
    assert after == before
    assert processor.database_path.read_bytes() == source
    assert not list(processor.output_dir.parent.glob(".stage2-staging-*"))


def test_publication_failure_restores_backup(processor: DataProcessor, monkeypatch: pytest.MonkeyPatch) -> None:
    """Restore a previous published snapshot when the final directory rename fails."""
    processor.process()
    before = (processor.output_dir / "manifest.json").read_bytes()
    original = Path.rename

    def failed_publish(path: Path, target: Path) -> Path:
        """Fail the publication rename while allowing the previous snapshot to be restored."""
        if path.name == "snapshot":
            raise PermissionError("simulated publication failure")
        return original(path, target)

    monkeypatch.setattr(Path, "rename", failed_publish)
    with pytest.raises(PermissionError, match="Cannot publish processed results") as caught:
        processor.process()
    assert isinstance(caught.value.__cause__, PermissionError)
    assert (processor.output_dir / "manifest.json").read_bytes() == before
    assert processor.load_results()["class_balance"].flight_count.sum() == 4


@pytest.mark.parametrize("kind", ["json", "table_path", "missing_parquet", "corrupt_parquet"])
def test_invalid_cached_artifacts(processor: DataProcessor, kind: str) -> None:
    """Treat cache metadata and saved tables as fallible inputs with useful errors."""
    processor.process()
    manifest = processor.output_dir / "manifest.json"
    expected = ValueError
    if kind == "json":
        manifest.write_text("{", encoding="utf-8")
    elif kind == "table_path":
        data = json.loads(manifest.read_text(encoding="utf-8"))
        data["tables"].append("../outside")
        manifest.write_text(json.dumps(data), encoding="utf-8")
    elif kind == "missing_parquet":
        (processor.output_dir / "class_balance.parquet").unlink()
        expected = FileNotFoundError
    else:
        (processor.output_dir / "class_balance.parquet").write_bytes(b"invalid parquet")
    with pytest.raises(expected):
        processor.load_results()


def test_unrelated_output_is_not_replaced(processor: DataProcessor) -> None:
    """Never move or delete a source ancestor or a directory containing unrelated files."""
    processor.output_dir = processor.database_path.parent
    with pytest.raises(ValueError, match="must not contain the source database"):
        processor.process()
    processor.output_dir = processor.database_path.parent / "stage2"
    processor.process()
    unrelated = processor.output_dir / "notes.txt"
    unrelated.write_text("keep me", encoding="utf-8")
    with pytest.raises(ValueError, match="unrelated files"):
        processor.process()
    assert unrelated.read_text(encoding="utf-8") == "keep me"


def test_prediction_allowlist_cannot_admit_target(processor: DataProcessor, joined: pd.DataFrame,
                                                monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail explicitly if later configuration accidentally adds a target feature."""
    featured = processor.engineer_features(processor.handle_missing_values(processor.handle_anomalies(joined)))
    monkeypatch.setattr("src.processing.PREDICTION_FEATURES", [*PREDICTION_FEATURES, "arrival_delay"])
    with pytest.raises(ValueError, match="excluded features: arrival_delay"):
        processor.prediction_features(featured)


def test_input_validation_survives_optimized_python() -> None:
    """User-input protection must remain active when Python removes assert statements."""
    code = """
from src.processing import DataProcessor
checks = [lambda: DataProcessor(chunksize=True), lambda: DataProcessor().create_target(None)]
for check in checks:
    try:
        check()
    except ValueError:
        continue
    raise RuntimeError('Validation disappeared under -O')
"""
    result = subprocess.run([sys.executable, "-O", "-c", code], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr


def test_read_only_connection_rejects_writes(processor: DataProcessor) -> None:
    """Processing connections enforce source immutability in SQLite itself."""
    before = processor.database_path.read_bytes()
    with closing(get_connection(processor.database_path, read_only=True)) as connection:
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            connection.execute("DELETE FROM flights")
    assert processor.database_path.read_bytes() == before


def test_directory_instead_of_csv(raw_dir: Path, tmp_path: Path) -> None:
    """Reject a directory masquerading as a file before creating a destination."""
    csv = raw_dir / "flights.csv"
    csv.unlink()
    csv.mkdir()
    with pytest.raises(ValueError, match="regular CSV file"):
        initialize_database(raw_dir, tmp_path / "source.db")
    assert not (tmp_path / "source.db").exists()


def test_late_csv_parse_failure_rolls_back_and_closes(raw_dir: Path, tmp_path: Path) -> None:
    """A parser failure after a valid chunk rolls back all inserts and releases its reader."""
    csv = raw_dir / "flights.csv"
    with csv.open("a", encoding="utf-8") as stream:
        stream.write('"unterminated record\n')
    with closing(get_connection(tmp_path / "source.db")) as connection:
        create_tables(connection)
        load_airports(connection, raw_dir / "airports.csv")
        load_airlines(connection, raw_dir / "airlines.csv")
        with pytest.raises(pd.errors.ParserError, match="flights.csv") as caught:
            load_flights(connection, csv, chunksize=1)
        assert isinstance(caught.value.__cause__, pd.errors.ParserError)
        assert connection.execute("SELECT COUNT(*) FROM flights").fetchone()[0] == 0
        assert not connection.in_transaction
    # On Windows, an unclosed CSV handle would prevent this rename.
    csv.rename(raw_dir / "failed_input.csv")


@pytest.mark.parametrize("hour", [-1, 24, 1.5, np.nan])
def test_feature_hour_guard(processor: DataProcessor, joined: pd.DataFrame, hour: float) -> None:
    """Direct feature calls reject invalid hours instead of creating missing categories."""
    frame = processor.handle_anomalies(joined)
    frame["scheduled_hour"] = hour
    with pytest.raises(ValueError, match="scheduled_hour integers in 0-23"):
        processor.engineer_features(frame)


def test_first_artifact_failure_publishes_nothing(processor: DataProcessor,
                                                monkeypatch: pytest.MonkeyPatch) -> None:
    """A failed first run leaves no misleading completion manifest or partial output."""
    def denied(*args: object, **kwargs: object) -> None:
        """Reject the first artifact write so no partial output can be published."""
        raise PermissionError("simulated first write failure")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", denied)
    with pytest.raises(PermissionError, match="first write failure"):
        processor.process()
    assert not processor.output_dir.exists()
    assert not list(processor.output_dir.parent.glob(".stage2-staging-*"))


def test_failed_rollback_retains_recoverable_backup(processor: DataProcessor,
                                                   monkeypatch: pytest.MonkeyPatch) -> None:
    """Even if publication and restore both fail, retain and identify the old snapshot."""
    processor.process()
    before = (processor.output_dir / "manifest.json").read_bytes()
    original = Path.rename

    def fail_publish_and_restore(path: Path, target: Path) -> Path:
        """Deny publication and rollback renames to exercise retained-backup recovery."""
        if path.name in {"snapshot", "previous"}:
            raise PermissionError("simulated rename denial")
        return original(path, target)

    monkeypatch.setattr(Path, "rename", fail_publish_and_restore)
    with pytest.raises(OSError, match="previous results are preserved at") as caught:
        processor.process()
    stages = list(processor.output_dir.parent.glob(".stage2-staging-*"))
    assert len(stages) == 1
    backup = stages[0] / "previous"
    assert str(backup) in str(caught.value)
    assert (backup / "manifest.json").read_bytes() == before
