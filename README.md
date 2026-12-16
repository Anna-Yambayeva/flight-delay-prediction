# Flight Delay Prediction System

## Project Overview

Programming for Data Science final exam project, Topic 1. Stages 1 and 2 from the
supplied five-page `EXAM.pdf` are implemented: relational SQLite ingestion, SQL,
audited cleaning, deterministic feature engineering and an executed EDA notebook.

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
│   ├── queries.py           # SQL aggregations returning DataFrames
│   └── processing.py        # DataProcessor, cleaning audit, features and Pandas EDA
├── tests/
│   ├── __init__.py
│   ├── test_database.py
│   └── test_processing.py
├── report.ipynb             # Executed Stage 2 analytical draft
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
Stage 2 tests additionally cover target boundaries, eligibility, missing/invalid
measurements, confirmed versus ambiguous duplicates, chunk boundaries, calendar
and distance bins, unresolved airport subsets, cached outputs, persisted row counts,
unchanged source SQLite bytes and the future prediction-feature allowlist.
All **39 tests** passed: the original 18 plus 21 new processing test cases. Validation
used Python 3.14.0, Pandas 3.1.2, NumPy 2.5.5, Matplotlib 3.11.2 and PyArrow 26.0.1.
All 15 notebook code cells executed sequentially without errors. The persisted
eligible dataset was checked to contain 5,714,008 rows and 49 columns; 18 small
report tables and five preliminary plots accompany it locally.

On Windows, if pytest cannot create its system temporary directory, use a writable
local directory. The following paths stay within this repository:

```powershell
$env:TEMP = Join-Path (Get-Location) '.pytest_tmp'
$env:TMP = $env:TEMP
New-Item -ItemType Directory -Force -Path $env:TEMP | Out-Null
python -m pytest -q --basetemp="$env:TEMP\flight_tests" -p no:cacheprovider
```

## Stage 2: DataProcessor and Preprocessing

```shell
python -m src.processing
```

`DataProcessor` owns extraction, diagnostics, type correction, duplicate handling,
anomaly flags, missing indicators, eligibility, target creation, weather alignment,
feature engineering and descriptive tables. It reads only the 14 persisted flight
columns in date-aligned SQL chunks, joins the one prior weather report through the
Stage 1 SQL rule, and validates the Pandas merge as one-to-one. Dates are carried
across read-block boundaries so substantive duplicate keys cannot straddle chunks.

| Stage 2 requirement from EXAM.pdf | Implementation evidence |
| --- | --- |
| Use Pandas and NumPy | DataFrames, nullable dtypes, vectorized transforms, NumPy histogram and IQR diagnostics |
| Diagnose and handle missing values, duplicates, anomalies and incorrect types | Quality Summary, sequential audit, missing/invalid flags, targeted coercion and synthetic regression tests |
| Reshape data and engineer features | Validated weather merge, Pandas groupby summaries, weekday/hour pivot_table and deterministic calendar/route/distance features |
| Explore data | Executed report with full-cohort summaries, class balance, coverage, five plots, calculated findings and limitations |

The pipeline keeps all original SQLite rows. It removes only identical stored
flight-content repeats (excluding the generated ID), flags conflicting substantive
keys, and excludes unusable core rows and ineligible outcomes from the analytical
cohort. Core keys include date, airline, flight number, origin, destination and
scheduled departure; reused flight numbers alone are not duplicates.

Distance <=0 and suspect weather measurements become missing with flags, rather
than causing a whole-flight deletion. Generous review bounds are [-150,150] F,
[0,250] knots, [0,20] inches/hour and [0,200] visibility miles. Bounds do not establish
measurement accuracy. Negative arrival delays and IQR outliers remain in the data;
absolute delays over 1,440 minutes receive a diagnostic flag only.

No mean/median imputation, scaling, encoding or model fitting occurs. Unknown weather
and distance remain missing. `has_precipitation` is nullable; absence of a report
does not create a dry/calm observation. Missing indicators are deterministic.

### Features and Leakage Policy

The processor creates scheduled hour, weekday (Monday=0), month, weekend, Northern
Hemisphere season, time of day, distance category, identified route, weather-availability,
precipitation and measurement-missing indicators. Distance categories are short
<=500 miles, medium (500,1500], and long >1500. See the notebook's generated Feature
Dictionary for every variable, unit, dtype and intended use.

The future prediction cutoff is **scheduled departure minus 30 minutes**. The explicit
`PREDICTION_FEATURES` allowlist contains only scheduled/calendar/route/distance inputs.
`prediction_features()` rejects unresolved airport rows. It excludes actual delays,
cancelled/diverted outcomes, target labels, descriptive group delay rates and all
retrospective weather. Weather publication latency is unverified, so the current
departure-time alignment is for EDA only. Later imputation/encoding/scaling must be
fitted after a chronological split inside a scikit-learn Pipeline.

### Generated Artifacts and Performance

The default output directory is `data/processed/stage2/`, excluded from Git:

- `cleaned/part-*.parquet`: eligible, cleaned and featured flights.
- `unresolved_airports/part-*.parquet`: separately retained unresolved airport records,
  including ineligible outcomes, with original identifiers.
- Small Parquet tables: quality before/after, sequential cleaning audit, descriptive
  statistics, anomaly counts, feature dictionary, seven delay summaries, coverage,
  class balance, histogram and weekday/hour pivot.
- `manifest.json`: actual counts, time policies and SHA-256 fingerprints of the
  source database and processing/join code. The manifest is written only on success.
- `figures/`: five report plots generated when running the notebook.

Only compact EDA columns are read back once to compute exact full-cohort medians,
group statistics and the pivot. Plot bins and all main statistics use the complete
eligible cohort; no random sample is used. The rich dataset stays partitioned on disk.

```shell
python -m src.processing --chunksize 100000 --min-route-flights 100
python -m src.processing --reuse-existing
```

The default command regenerates owned Parquet parts. Cache reuse requires matching
database and code hashes. `load_results()` reads small report tables without loading
all cleaned flights. Processing does not modify the source database.

## Analytical Notebook

After activating the environment, installing requirements and creating the database:

```shell
python -m src.processing
python -m ipykernel install --prefix .venv --name flight-delay-project --display-name "Python (Flight Delay Project)"
python -m jupyter lab report.ipynb
```

Select **Python (Flight Delay Project)**, then **Restart Kernel and Run All Cells**
from the repository root. The notebook calls the modules in `src/`, reuses outputs
only when hashes match, and retains executed tables and five labeled plots. Its
twelve sections cover the problem, data/database, quality, cleaning, features, EDA,
computed findings, limitations and next steps. It is a draft, not the final polished
or rendered submission report.

## Current Project Status

Stages 1 and 2 are implemented. The requested DataProcessor class and transformation
tests support later architecture/testing work. Raw data, SQLite and processed
Parquet files remain local artifacts. The executed EDA draft includes preliminary
visualizations; model training and final report presentation remain future work.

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

The Stage 2 real-data audit found no exact stored-content duplicates, ambiguous keys,
invalid core rows, nonpositive distances or weather values outside the review bounds.
It excluded 89,884 cancelled and then 15,187 diverted flights. These account for all
105,071 unknown arrival delays, leaving no additional unknown-target rows at the last
filter step. The final cohort has **5,714,008 flights**, including **1,023,498 delayed
(17.9121%)** and **4,690,510 not delayed (82.0879%)**. All 32 arrival delays over one
day are retained. Median arrival delay is -5 minutes; the range is -87 to 1,971.

Numeric airport identifiers affect 486,165 source rows and 482,878 eligible rows.
Identified-route analysis therefore covers 5,231,130 eligible flights (91.55%), with
October excluded. No historical mapping has been invented. Weather matches 626,643
eligible flights (10.97%); remaining flights stay in the main cohort. The notebook
shows coverage by airport/month and states the resulting seasonal/geographic bias.

## Planned Development Stages

1. Stage 1: database ingestion and SQL (completed in the first commit).
2. Stage 2: audited cleaning, missingness diagnostics, reshaping, features and EDA
   (this second commit); verified historical airport crosswalk remains unavailable.
3. Stage 3: refine architecture as later modeling responsibilities emerge; DataProcessor exists.
4. Stage 4: extend defensive/transform tests as later functionality is introduced.
5. Stage 5: refine the draft visualizations and written report presentation.
6. Stage 6: leakage-safe preprocessing with ColumnTransformer/Pipeline, chronological
   train/test split, two algorithms and appropriate classification metrics.

Final submission must include at least five meaningful incremental commits, a fully
executable notebook or Quarto report, a rendered HTML/PDF report and an accessible
GitHub repository. Final presentation, modeling and publication are future deliverables.
