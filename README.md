# Flight Delay Prediction System

## Project Overview

Programming for Data Science final exam project, Topic 1. All six technical stages
from the supplied five-page `EXAM.pdf` are implemented: relational ingestion, SQL,
audited cleaning, OOP, defensive tests, analytical visualisation and chronological
ML Pipelines. The executed [report.ipynb](report.ipynb) and rendered
[report.html](report.html) contain actual results. Team-member names must be filled
by the submitting team; publication of the final commit requires the owner's action.

## Business Problem

Flight delays disrupt passenger connections and airport operations. The
system investigates delay patterns and predicts arrival delays exceeding 15 minutes
using information available before departure.

## Research Questions

1. Which routes and airports have the highest flight delay rates?
2. Which departure hours and days of the week are associated with the highest delay rates?
3. How are weather conditions associated with flight delays?
4. How accurately can machine learning predict arrival delays exceeding 15 minutes?

The notebook answers all four questions, with full-cohort descriptive results and
an untouched later test set for predictive evaluation. Predictive performance is
modest; the report explains why majority-class accuracy is insufficient.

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

Models exclude actual delays, actual arrival/departure times, cancellation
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
│   ├── processing.py        # DataProcessor, cleaning audit, features and Pandas EDA
│   ├── reporting.py         # Report summaries, exact box statistics and raw delay-cause extraction
│   ├── visualization.py     # Reusable Matplotlib/Seaborn figures and 300 dpi export
│   └── models.py            # ModelPipeline, chronological selection/evaluation, CLI
├── tests/
│   ├── __init__.py
│   ├── test_database.py
│   ├── test_processing.py
│   ├── test_defensive.py
│   ├── test_reporting.py
│   ├── test_visualization.py
│   ├── test_models.py
│   └── test_model_visualization.py
├── report.ipynb             # Executed analytical and ML report
├── report.html              # Standalone rendered submission report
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

Clone the actual configured repository, then use Python 3.10 or newer:

```shell
git clone https://github.com/attilabeys/flight-delay-prediction.git
cd flight-delay-prediction
```

From the repository root on Windows PowerShell:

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

## Unit Testing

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
Stage 2 validation passed all **39 tests**: 18 ingestion/SQL and 21 processing cases. Validation
used Python 3.14.0, Pandas 3.1.2, NumPy 2.5.5, Matplotlib 3.11.2 and PyArrow 26.0.1.
All 15 notebook code cells executed sequentially without errors. The persisted
eligible dataset was checked to contain 5,714,008 rows and 49 columns; 18 small
report tables and five preliminary plots accompany it locally.

### Testing Instructions

Run `python -m pytest -q` from the repository root with the environment activated.
`requirements.txt` already includes `pytest` and the Parquet engine `pyarrow`;
no pytest configuration or machine-specific source paths are required for discovery.

On Windows, if pytest cannot create its system temporary directory, use a writable
local directory. The following paths stay within this repository:

```powershell
$env:TEMP = Join-Path (Get-Location) '.pytest_tmp'
$env:TMP = $env:TEMP
New-Item -ItemType Directory -Force -Path $env:TEMP | Out-Null
python -m pytest -q --basetemp="$env:TEMP\flight_tests" -p no:cacheprovider
```

The equivalent fallback using a writable directory under your user profile is:

```powershell
$env:TEMP = "$HOME\pytest_temp"
$env:TMP = "$HOME\pytest_temp"
New-Item -ItemType Directory -Force -Path $env:TEMP
python -m pytest -q --basetemp="$env:TEMP\flight_tests" -p no:cacheprovider
```

Use a dedicated `--basetemp` directory: pytest manages its contents. During Stage 4
validation, the system temporary directory returned `PermissionError` before fixture
setup. The repository-local fallback completed **101 tests**, including every original
39 test, with **no skips or xfails and no warnings**. All fixtures are tiny and local.
The standard command also passed 101 tests after setting a writable `TEMP`/`TMP`,
with one environment-specific pytest-cache permission warning. Disabling the cache
with the documented fallback avoids that warning. SHA-256 checks confirmed that
the source SQLite snapshot and all four raw CSVs remained unchanged. At that
checkpoint, the executed notebook and previous test modules were not edited.

### Test Coverage

This is scenario coverage, not a measured line-coverage percentage. The original
test modules are unchanged. `tests/test_defensive.py` adds 62 regression cases.

| Test case | Expected behavior | Actual result |
| --- | --- | --- |
| Target delays -5, 0, 15, 15.01, 35, missing | 0, 0, 0, 1, 1, missing | Passed |
| Missing outcomes, weather and distance | Preserve unknown values and missing indicators | Passed |
| Confirmed/ambiguous duplicates and reused flight numbers | Remove only identical content; preserve legitimate flights across dates and chunk boundaries | Passed |
| Mandatory empty inputs; optional analytical subgroups | Raise ValueError where required; allow empty subgroups and filtered chunks | Passed |
| Wrong frame types, missing/duplicate columns and invalid parameters | Explicit ValueError before processing or writing | Passed |
| Missing, directory, corrupt or incompatible SQLite source | FileNotFoundError, ValueError or sqlite3.Error; no output publication | Passed |
| PRIMARY KEY, FOREIGN KEY and schema creation failures | Preserve constraints and roll back failed operations | Passed |
| Empty, malformed, undecodable, nonnumeric and invalid-timestamp CSVs | Contextual exceptions; preserve previous database bytes | Passed |
| Access denied and late chunk parser failures | Preserve exception cause, roll back and release file handles | Passed |
| Duplicate, future, stale or invalid weather reports | Reject invalid merge without inflating flights | Passed |
| Negative, fractional, inconsistent or discontinuous audit counts | Explicit ValueError | Passed |
| No input/eligible flights; failed first/repeat Parquet writes | No partial published result; previous snapshot and source remain intact | Passed |
| Failed final rename; failed restore | Restore old snapshot, or retain backup and report its path | Passed |
| Corrupt cache metadata/tables and unrelated output files | Reject invalid cache or unsafe replacement | Passed |
| Read-only connections, leakage allowlist and optimized Python | Reject writes/leaking features; validation remains active under -O | Passed |

## Defensive Programming

Validation occurs at filesystem, ingestion, transformation and artifact boundaries.
The public `DataProcessor` architecture and cleaning policies remain in place.
Inputs are checked with explicit exceptions; internal invariants use assertions.
Processing opens SQLite in read-only mode, so a missing source cannot silently
become an empty database and SQL writes are denied by SQLite itself.

### Exception Handling

Missing regular files raise `FileNotFoundError`; directories, invalid parameters,
invalid frame schemas/types and unusable cohorts raise `ValueError`. Access denial
preserves `PermissionError`, malformed CSVs preserve `pandas.errors.ParserError`,
and database failures preserve SQLite exception categories, including
`sqlite3.IntegrityError` for key violations. Existing missing-column `ValueError`
contracts are retained. Errors identify relevant paths, columns, tables or operations;
translated errors retain the original cause with `raise ... from error`.

Connections and CSV chunk readers close on failure. Schema creation and flight
chunks use transactions. Initialization validates a temporary database before
replacing the existing one. Processing builds a complete sibling staging directory
and publishes only after all Parquet tables and the manifest succeed. A failed
publication restores the previous snapshot; if restore also fails, the exception
identifies the retained backup. Cleanup failures are logged rather than masking
the primary exception. Publication protects against handled failures, but the
directory rename sequence is not a concurrent-reader or power-loss transaction.
Rebuilding temporarily requires disk space for both old and new artifact snapshots.
Existing output directories must contain only recognized pipeline artifacts.

### Assertions and Sanity Checks

Internal assertions verify enabled foreign keys, unique generated flight IDs,
required analysis columns, binary and known eligible targets, the strict delay
threshold, unchanged weather-merge cardinality, hours in 0-23, row conservation
and the absence of excluded prediction features. Explicit checks additionally
validate merge timing, positive unique input IDs, audit step continuity and final
counts. User-input protection remains active under `python -O`; a subprocess test
verifies this. Valid empty analytical subgroups remain supported.

| Stage 4 requirement from EXAM.pdf | Implementation evidence |
| --- | --- |
| Exception handling and assertions | Contextual errors, chained causes, transactions, resource closure, protected publication and documented invariants in database.py/processing.py |
| Unit tests for target creation, missing values, duplicates and empty DataFrames | Original regression suite plus the exact six-value target matrix, mandatory/optional empty-input checks and defensive failure tests; 101 cases passed |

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

No statistical imputation, scaling, encoding or model fitting occurs in DataProcessor. Unknown weather
and distance remain missing. `has_precipitation` is nullable; absence of a report
does not create a dry/calm observation. Missing indicators are deterministic.

### Features and Leakage Policy

The processor creates scheduled hour, weekday (Monday=0), month, weekend, Northern
Hemisphere season, time of day, distance category, identified route, weather-availability,
precipitation and measurement-missing indicators. Distance categories are short
<=500 miles, medium (500,1500], and long >1500. See the notebook's generated Feature
Dictionary for every variable, unit, dtype and intended use.

The prediction cutoff is **scheduled departure minus 30 minutes**. The explicit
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
- `figures/`: report plots generated at 300 dpi when running the notebook.

Only compact EDA columns are read back once to compute exact full-cohort medians,
group statistics and the pivot. Plot bins and all main statistics use the complete
eligible cohort; no random sample is used. The rich dataset stays partitioned on disk.

```shell
python -m src.processing --chunksize 100000 --min-route-flights 100
python -m src.processing --reuse-existing
```

The default command publishes a complete replacement of owned processing artifacts;
notebook figures are regenerated when the notebook runs. Cache reuse requires matching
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
only when hashes match, and retains its executed tables and plots. Its nineteen
sections cover the questions, data/database, quality, cleaning, features, EDA,
visualisation, architecture, defensive tests, leakage prevention, ML methodology,
evaluation, comparison, research answers, limitations and conclusion.

`MIN_ROUTE_FLIGHTS` and `MIN_AIRPORT_FLIGHTS` in the setup cell configure the
minimum eligible count for route and airport rankings (100 by default). The report
shows Top 10 routes, Top 10 origin/destination airports, airline means/medians,
hour/weekday/month patterns, the weekday/hour pivot and four weather dimensions.
Identified route/airport rankings exclude unresolved October BTS airport pairs;
time and airline summaries retain them. Every descriptive result uses the full
applicable cohort; only ML fitting is sampled after date splitting. Weather counts
refer to matched flights, with unknown
measurements separate and distinct station/time counts shown to expose report reuse.

`src/reporting.py` supplements the existing processor without modifying ingestion
or the source database. Original delay-cause columns are streamed from the raw CSV,
with row identities/outcomes checked against SQLite before linking to cleaned IDs.
Coverage is measured over all source flights; allocated-minute summaries use cleaned
eligible arrivals delayed >15 minutes. Recorded zeros and missing allocations stay
distinct. The reporting threshold of >=15 minutes differs from the strict project
target, so exactly-15-minute flights are shown separately. Delay causes remain
excluded from prediction inputs.

The expanded report adds 12 small fixture tests for cohort denominators, weather
boundaries and missingness, unavailable causes and source alignment. A further
31 visualization tests verify plotted values, exact box statistics, counts, sorting,
300 dpi PNG export, missing data and invalid inputs. At the fourth-commit checkpoint
all **144 tests** passed and the notebook executed 18 code cells with ten figures.
The final ML validation results are documented below.

## Stage 5: Data Visualisation

Install the updated requirements, including Seaborn, then restart and run the
existing notebook. `src/visualization.py` owns chart construction and exports;
the notebook calls its functions and places each chart beside its analytical table.
The white-background theme, restrained blue/orange/gray palette, readable font sizes
and 300 dpi exports are shared. Figures are saved under
`data/processed/stage2/figures/` and embedded in `report.ipynb`.

| Figure | Function / data policy |
| --- | --- |
| Arrival delay histogram | `plot_arrival_distribution`: all existing full-range histogram counts; 15-minute marker; logarithmic flight-count axis; no trimmed observations |
| Airline arrival-delay boxplot | `plot_airline_boxplot`: exact full-cohort Q1/median/Q3 and Tukey whiskers from `airline_boxplot_statistics`; individual outlier markers hidden, counts and min/max displayed; no observations deleted |
| Hourly delay-rate line | `plot_hourly_delay`: local scheduled hours, annotated maximum and weighted overall delay-rate reference |
| Weekday/hour heatmap | `plot_weekday_hour_heatmap`: existing Pandas pivot, Monday–Sunday order, percentages and masked unknown cells |
| Top 10 identified routes | `plot_routes`: configurable minimum count, percentage/count annotations, numeric BTS IDs excluded |
| Origin airports, destination airports and airlines | Three `plot_performance` figures with sorted categories, percentages and counts; identified airport rankings exclude October |
| Weather categories | `plot_weather_comparisons`: precipitation, visibility, wind and temperature panels; matched ATL/JFK/LAX flights only, unknown readings explicit |
| Registered delay causes | `plot_delay_reasons`: shares of observed allocated cause minutes for eligible arrivals delayed >15 minutes; missing allocations remain unknown |

All figures use complete applicable cohorts, including exact boxplot statistics;
there is no plot sample or random-state dependency. Outliers remain in the dataset.
The existing processor cache is reused when its fingerprint matches; changing plot
style does not trigger another cleaning run. Only the compact columns needed for
supplementary statistics are read from existing Parquet parts.

| Stage 5 requirement from EXAM.pdf | Evidence |
| --- | --- |
| At least three distinct informative visualization types | Histogram, boxplot, line chart, heatmap and horizontal/vertical bar charts |
| Clear titles, labeled axes and units | Every figure has titles and labels; percentages, minutes, counts and weather units are explicit |
| Brief written interpretation for every plot | Calculated findings, research-question relevance and limitations directly below each figure |

The report preserves the cleaning audit, four research questions, class distribution
and leakage policy. Stage 6 adds predictive evaluation and the rendered HTML below.

## Current Project Status

Stages 1–6 are implemented. The DataProcessor class retains the existing
modular architecture. Raw data, SQLite and processed
Parquet files remain local artifacts. The executed analytical report includes
modular, print-resolution visualizations, chronological ML evaluation and HTML export.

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

## Development Stages

1. Stage 1: database ingestion and SQL (completed in the first commit).
2. Stage 2: audited cleaning, missingness diagnostics, reshaping, features and EDA
   (completed in the second commit); verified historical airport crosswalk remains unavailable.
3. Stage 3: modular source package and the DataProcessor class with documented methods
   (implemented alongside the database and processing stages).
4. Stage 4: defensive programming, invariant checks and unit tests (completed in the third commit).
5. Stage 5: reusable visualizations and the expanded analytical report (completed in the fourth commit).
6. Stage 6: leakage-safe ColumnTransformer/Pipeline, chronological train/validation/test
   split, Logistic Regression, Random Forest and Dummy baseline with six metrics,
   plus the executed notebook and rendered HTML (fifth commit).

Final submission must include at least five meaningful incremental commits, a fully
executable notebook or Quarto report, a rendered HTML/PDF report and an accessible
GitHub repository. The configured repository is public. Publication of the fifth
commit and course-portal submission remain the owner's responsibility; no push is
performed by this task.

## Stage 6: Reproducible ML Experiment

After installation, data acquisition, SQLite initialization and processing above:

```shell
python -m src.processing --reuse-existing
python -m src.models
```

`ModelPipeline` scans projected cleaned Parquet columns, excludes the existing
`airport_identifier_unresolved` subset from prediction, and separates complete
dates nearest cumulative 70%/85% boundaries before learning any transformation.
The 13-column feature allowlist is unchanged; extra prediction columns raise an
error. Actual outcomes, reported causes, global group delay rates and historical
weather are excluded at the minus-30-minute cutoff. Weather reporting latency
is unverified, so it remains in EDA.

| Population | Date range | Flights | Delayed (%) |
| --- | --- | ---: | ---: |
| Training population | 2015-01-01–2015-08-20 | 3,662,141 | 19.8029 |
| Actual fitting sample | Same earlier interval; random_state=42 | 500,000 | 19.7912 |
| Validation | 2015-08-21–2015-11-09; October absent | 778,233 | 12.7832 |
| Test | 2015-11-10–2015-12-31 | 790,756 | 17.9027 |

The total predictive population is **5,231,130**. The other **482,878** eligible
numeric-airport flights remain in SQLite and EDA. Their exclusion removes October
and introduces seasonal coverage bias. Each model fits the same 500,000 uniformly
sampled training IDs after splitting; neither holdout is sampled. Approximately
7.65 GiB physical RAM, with under 1 GiB initially available, motivated bounded
loading, sparse encoding and 50,000-row prediction batches. This reduces rare-route
training coverage compared with fitting all 3.66 million earlier flights.

Each candidate has its own sklearn Pipeline: numerical median imputation/scaling
and categorical mode imputation/sparse unknown-tolerant one-hot encoding inside
ColumnTransformer, followed by its classifier. All learned values come from the
training sample. Nullable Pandas/PyArrow and boolean inputs are normalized without
estimating statistics. No global get_dummies, scaling or statistical imputation is used.

Logistic Regression (lbfgs, default L2 strength, max_iter=300, tol=0.0001) and
Random Forest (60 trees, depth 16, leaf minimum 40, sqrt feature subsets, two
workers) compare ordinary and balanced class weights. Both use random_state=42.
DummyClassifier uses the most frequent training class. Hyperparameters are fixed
in code before test evaluation. Validation AP selects each family's weight option
and the overall algorithm, with validation F1 breaking ties; a separate threshold
maximizes validation F1. The test set never selects weights, algorithm or threshold.

Actual test metrics at the standard threshold 0.5:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Average Precision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dummy | 0.8210 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.1790 |
| Logistic Regression, ordinary | 0.8204 | 0.3307 | 0.0030 | 0.0059 | 0.5932 | 0.2302 |
| Random Forest, ordinary | 0.8210 | 0.0000 | 0.0000 | 0.0000 | 0.6053 | 0.2407 |

**Validation selects ordinary Logistic Regression** (AP 0.1773 vs ordinary RF
0.1755). Its validation-F1 threshold 0.2137 yields test precision **0.2391**,
recall **0.4047**, F1 **0.3006** and accuracy **0.6628**. RF's validation threshold
0.2062 yields test precision 0.2285, recall 0.5909 and F1 0.3296. RF's better test
ranking does not trigger reselection: doing so would tune on the test set. Balanced
weights were evaluated on validation but did not improve the chosen ranking metric.
The notebook contains actual per-candidate validation metrics, measured fit and
prediction times, both 0.5 confusion matrices, ROC/PR curves, metric comparisons
and correctly mapped coefficients/importances. Importance is associative and
affected by correlated features and category cardinality. A single historical
holdout, seasonal prevalence shift and sampled training limit generalization.

Generated models/results are ignored under `data/processed/stage6/`. The notebook
reuses only this project's trusted local Joblib artifact when code, processor
manifest, configuration and library fingerprints match. Do not load model files
from untrusted sources. `python -m src.models --fresh` retrains; the default cache
preserves original measured fit/prediction timings. `--max-train-rows N` explicitly
changes the reproducible training cap and invalidates reuse.

## Execute and Render the Final Report

To execute with a fresh kernel and save real outputs from the repository root:

```shell
python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=python3 --ExecutePreprocessor.timeout=1200 report.ipynb
python -m jupyter nbconvert --to html report.ipynb
```

Alternatively use **Restart Kernel and Run All Cells** in JupyterLab. On Windows,
set the writable TEMP/TMP fallback above if required. The final `report.html` is
committed at the repository root; double-click it in a browser (or use
`Start-Process .\report.html` in PowerShell). Tables and PNG outputs are embedded,
so viewing the report does not require Python, Jupyter or local datasets. External
source hyperlinks require internet access. The probability equation is plain text
and does not depend on online formula rendering.

## Final Exam Audit

Final validation passes **184 tests**, comprising the previous 144 cases, 34 ML
pipeline cases and six ML visualisation cases, with no skips, xfails or warnings.
`python -m pip check` reports no broken requirements. The tested environment uses
Python 3.14.0, pandas 3.1.2, NumPy 2.5.5, scikit-learn 1.10.0, SciPy 1.18.1,
PyArrow 26.0.1, Matplotlib 3.11.2, Seaborn 0.13.2 and nbconvert 7.18.0.
Dependency bounds permit compatible versions on older supported Python; exact
numerical reproduction should use the tested versions and documented source hashes.
All 208 classes/functions/methods in src and tests have meaningful English docstrings.
A real reproducible 5,000-row cleaning sample leaves 4,832 eligible flights without
mutating its input; SQLite and all four raw CSV SHA-256 hashes remain unchanged.
The final notebook executes all **27 code cells** sequentially in a fresh kernel.
The standalone HTML contains **50 tables and 14 embedded figures**. Browser review
confirms loaded images and no page-width overflow; all PNG exports are 300 dpi.

| Requirement | Implementation | Validation | Status |
| --- | --- | --- | --- |
| Stage 1 — SQL, 7 points | Four related SQLite tables; JOIN/WHERE/GROUP BY in queries.py | Constraint/ingestion tests; real SQL outputs in report | Implemented |
| Stage 2 — wrangling/EDA, 7 points | DataProcessor, Pandas/NumPy, missingness, duplicates, anomalies, typed features, merges and pivot | Cleaning conservation, full class counts, source immutability and EDA tests | Implemented |
| Stage 3 — architecture/OOP, 7 points | src package, DataProcessor and ModelPipeline; English docstrings | AST docstring audit; modular notebook calls | Implemented |
| Stage 4 — defensive tests, 5 points | Contextual exceptions, assertions, tiny pytest fixtures | Entire final regression suite passes; no real-data dependency in unit tests | Implemented |
| Stage 5 — visualisation, 5 points | Histogram, boxplot, lines, heatmaps, bars, ROC/PR and model effects | 300 dpi figures, labeled axes and calculated English interpretations | Implemented |
| Stage 6 — ML Pipelines, 6 points | Whole-day split before fitting; ColumnTransformer and independent classifier Pipelines | Two algorithms plus baseline on identical full test; leakage/missing/category/metric tests | Implemented |
| Repository/submission, 3 points | Public configured GitHub repository, five incremental local commits after this task, executed notebook and root HTML | Local artifacts and history checked; final commit intentionally not pushed | Local work complete; publish final commit and submit URL/HTML |

These are implementation checks against the 40-point rubric, not a guaranteed
instructor grade. Fill the team-member field, publish the final local commit with
the owner's approval, and submit the repository URL plus report.html to the course
portal. Large raw CSVs, SQLite, Parquet, virtual environments and model artifacts
remain ignored.
