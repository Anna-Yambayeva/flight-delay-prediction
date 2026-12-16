# Flight Delay Prediction System

## Project Overview

Programming for Data Science final exam project, Topic 1. This first commit implements
Stage 1 (Database Management & SQL) from the supplied five-page `EXAM.pdf`.
It provides a reproducible CSV-to-SQLite workflow and SQL results as Pandas DataFrames.

## Business Problem

Flight delays disrupt passenger connections and airport operations. The eventual
system will investigate delay patterns and predict arrival delays exceeding 15 minutes
using information available before departure.

## Research Questions

1. Which flight routes have the highest probability of delays exceeding 15 minutes?
2. How do scheduled departure time, airline and weather conditions relate to flight delays?
3. How accurately can machine learning models predict flight delays using information available before departure?

## Dataset Sources

The supplied flights, airlines and airports CSVs match the schema of the US DOT
[2015 Flight Delays and Cancellations dataset](https://www.kaggle.com/datasets/usdot/flight-delays).
The supplied weather file was rejected by the user. Its replacement contains real
[IEM airport observations](https://mesonet.agron.iastate.edu/request/download.phtml)
for ATL, JFK and LAX. See [data/README.md](data/README.md) for provenance, units,
download instructions, coverage and important limitations.

## Target Variable

For eligible flights, `is_delayed = int(arrival_delay > 15)`. Exactly 15 minutes is
class 0; negative delays are retained. Every analytical query excludes cancelled
flights, diverted flights and unknown arrival delays. These records remain in the
database; missing outcomes are never converted to class 0. SQL calculates this
target with `CASE`, without storing a redundant target column.

Future models must exclude actual delays, actual arrival/departure times, cancellation
outcomes and other information unavailable at prediction time. Split chronologically
before fitting imputers, encoders or scalers; fit them inside the training pipeline.
Historical observations will require an explicit prediction cutoff and reporting-latency
policy: an observation timestamp alone does not prove real-time availability.

## Project Structure

```text
.
├── EXAM.pdf
├── data/
│   ├── raw/                 # Local source files; ignored by Git
│   ├── processed/           # Local SQLite database; ignored by Git
│   └── README.md
├── src/
│   ├── __init__.py
│   ├── database.py          # Schema, loaders, atomic initialization, CLI
│   ├── fetch_weather.py     # Reproducible real-weather download
│   └── queries.py           # SQL aggregations returning DataFrames
├── tests/
│   ├── __init__.py
│   └── test_database.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Database Schema

| Table | Primary key | Main fields and relationships |
| --- | --- | --- |
| airports | airport_code (TEXT) | Code system, name, city, state, country, latitude, longitude, timezone |
| airlines | airline_code (TEXT) | Airline name |
| flights | flight_id (INTEGER) | Flight date/number, airline FK, origin and destination FKs, local scheduled timestamp/hour, optional UTC timestamp, departure/arrival delay, cancelled, diverted, distance |
| weather | (airport_code, observed_at_utc) | Airport FK, UTC observation time, temperature, wind, precipitation, visibility |

Dates and timestamps use ISO TEXT; measurements use REAL; flags and hours use INTEGER
with CHECK constraints. Every project connection enables `PRAGMA foreign_keys = ON`.
Indexes cover routes, airline, date, local hour, destination, and origin/UTC departure;
the weather primary key supports time lookups. `get_connection()` returns an owned
connection: use `contextlib.closing` to close it, as shown in the modules.

Flight IDs are one-based source row numbers. Ingestion preserves every source flight
row, including missing outcomes; original CSVs remain unchanged. This is schema
adaptation, not Stage 2 cleaning. A full initialization builds a temporary database,
checks integrity and foreign keys, closes it, then atomically publishes the snapshot.
Failure preserves an existing database. Repeat initialization rebuilds rather than
appends, so it reflects source corrections without adding duplicate flights.
Individual `load_*` functions insert into empty tables and use transactions; direct
repeat calls raise key errors. Use `initialize_database()` for repeatable ingestion.

October flights use numeric BTS airport identifiers. These are retained as explicitly
typed `BTS_ID` airport rows with NULL metadata, rather than guessed IATA mappings.
Consequently, route metrics for numeric codes are separate from IATA route metrics.
Resolve this documented limitation with a verified crosswalk before interpreting
full-year route rankings or building geographic ML features.

Weather matching uses the latest observation at or before scheduled departure, no
more than 60 minutes old. The composite primary key and scalar timestamp subquery
ensure at most one report per flight. Only ATL/JFK/LAX have verified configured
timezones and downloaded weather. Other airports and unresolved BTS identifiers
have NULL UTC departure timestamps and remain unmatched. DST ambiguous/nonexistent
wall times also remain unmatched. `2400` rolls over to the next local day.

## Installation

Use Python 3.10 or newer. From this repository root on Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

On macOS/Linux replace the activation command with `source .venv/bin/activate`.
SQLite is included with Python; no database server is needed.

## Database Initialization

Place `flights.csv`, `airports.csv`, and `airlines.csv` in `data/raw/` using the
instructions in [data/README.md](data/README.md). Download the replacement weather:

```shell
python -m src.fetch_weather
python -m src.database
```

The CLI prints the final actual count of each table. Large flights files are streamed
in chunks of 100,000 rows. The database appears at `data/processed/flights.sqlite3`
only after the entire load succeeds. Several million rows and indexes may take a few
minutes; leave sufficient disk space for an additional snapshot on repeat runs.

Optional paths and chunk sizes:

```shell
python -m src.database --raw-dir data/raw --database data/processed/flights.sqlite3 --chunksize 50000
```

## SQL Queries

```shell
python -m src.queries --min-flights 100
```

| Function | Result |
| --- | --- |
| most_delay_prone_routes | Origin/destination names and codes, eligible flight count, delayed count, mean delay (minutes), delayed percentage; configurable minimum count |
| peak_delay_hours | The same metrics by scheduled departure hour in origin-local time |
| airline_performance | The same metrics by airline code and name |
| weather_and_delays | The same metrics by airport and reported precipitation category; missing precipitation is a separate category |
| weather_coverage | Eligible/distinct flight count, weather matched and unmatched counts |

The four analytical queries use SQL JOIN, WHERE and GROUP BY. Aggregation happens
in SQLite; Pandas only materializes results. All delay metrics use arrival delay.
Mean delay includes early arrivals. Weather results describe association in a
three-airport subset, not causation or nationwide weather effects.

## Testing

```shell
python -m pytest -q
git status
```

Tests generate tiny temporary fixtures without downloading data. They cover keys,
foreign keys, row counts, target boundaries and exclusions, actual SQL aggregation,
weather timing/cardinality/coverage, repeat ingestion, input failures, snapshot
preservation, chunk rollback, numeric airport identifiers, midnight rollover and DST.
These are Stage 1 tests; the Stage 4 cleaning/transformation tests are still planned.

## Current Project Status

Stage 1 code and supporting tests are implemented. Raw data and generated SQLite
files are local artifacts intentionally excluded from Git. Dataset limitations are
documented; Stage 1 completion does not imply a production-ready prediction dataset.
No EDA, ML training, visualization or rendered analytical report is implemented yet.

The real-data initialization completed with 5,819,079 flights, 629 airport identifiers
(322 supplied IATA rows and 307 observed numeric BTS identifiers), 14 airlines and
26,396 real weather reports. SQLite integrity and foreign-key checks passed.
All 18 Stage 1 tests passed with `python -m pytest -q`. The full source retained
105,071 flights with unknown arrival delay; SQL excludes these from target metrics.
All four analytical queries and the coverage query completed on the full database.
The weather join returned 5,714,008 eligible rows and exactly 5,714,008 distinct
flight IDs: 626,643 matched prior reports and 5,087,365 were unmatched. This confirms
that the join did not inflate the flight population. Route and airline aggregation
use indexed identifiers before joining descriptive names to avoid a large temporary
sort. The query CLI emits UTF-8 to preserve accented airport names on Windows.

## Planned Development Stages

1. Stage 1: database ingestion and SQL (this commit).
2. Stage 2: audited data cleaning, verified airport crosswalk, missingness diagnostics,
   reshaping, feature engineering and EDA.
3. Stage 3: a documented DataProcessor or ModelPipeline class as responsibilities emerge.
4. Stage 4: defensive checks and at least four cleaning/transformation unit tests.
5. Stage 5: at least three distinct, labeled visualizations and interpretations.
6. Stage 6: leakage-safe preprocessing with ColumnTransformer/Pipeline, chronological
   train/test split, two algorithms and appropriate classification metrics.

Final submission must include at least five meaningful incremental commits, a fully
executable notebook or Quarto report, a rendered HTML/PDF report and an accessible
GitHub repository. Those are future deliverables; this first commit is local only.
