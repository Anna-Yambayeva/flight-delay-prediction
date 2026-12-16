# Data provenance and acquisition

## Flights and reference tables

The user supplied `flights.csv`, `airports.csv` and `airlines.csv`. Their headers
match [US DOT's 2015 Flight Delays and Cancellations on Kaggle](https://www.kaggle.com/datasets/usdot/flight-delays).
The Kaggle publisher attributes the underlying flight data to the US Department of
Transportation Bureau of Transportation Statistics. The supplied files' original
download history is not independently known; schema compatibility is verified.

Download that dataset's archive (a Kaggle account may be required), extract its
three files, and copy them directly into `data/raw/`. Do not put `flights.csv` inside
another `flights.csv/` directory. Retain the uppercase source headers.

| File | Observed scope | Fields and units |
| --- | --- | --- |
| flights.csv | 5,819,079 flight rows; January–December 2015, US domestic routes | YEAR/MONTH/DAY, AIRLINE, FLIGHT_NUMBER, airport identifiers, SCHEDULED_DEPARTURE (origin-local HHMM), DEPARTURE_DELAY and ARRIVAL_DELAY (minutes), CANCELLED/DIVERTED (0/1), DISTANCE (miles); additional source columns retained in raw CSV |
| airports.csv | Supplied IATA airport reference table | IATA_CODE, AIRPORT, CITY, STATE, COUNTRY, LATITUDE/LONGITUDE (decimal degrees) |
| airlines.csv | Supplied airline reference table | IATA_CODE, AIRLINE |

All 486,165 October rows use numeric BTS airport IDs instead of IATA codes.
The loader preserves them and creates identifier-only airport reference rows with
`code_system='BTS_ID'`; their name, geography and timezone remain NULL. These rows
are observed source identifiers, not fabricated airport metadata. Unknown alphabetic
airport codes fail ingestion. No flight rows are discarded to satisfy foreign keys.
The official BTS lookup download was attempted but the server connection failed;
no unverified numeric-to-IATA mapping is used.

This means October route counts do not combine with their IATA counterparts.
Resolve identifiers using a verified historical crosswalk before full-year route
interpretation. The [BTS TranStats portal](https://www.transtats.bts.gov/) is the
official starting point for airport lookup data.

## Replacement weather: IEM ASOS/METAR

The user explicitly rejected the initially supplied weather CSV. It is not used.
The replacement comes from the Iowa Environmental Mesonet at Iowa State University:

- [Download portal and variable definitions](https://mesonet.agron.iastate.edu/request/download.phtml).
- [Official API documentation](https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?help).

To reproduce the downloaded file:

```shell
python -m src.fetch_weather
```

The script requests routine reports (`report_type=3`), UTC (`tz=Etc/UTC`), starting
2014-12-31 00:00 UTC inclusive and ending 2016-01-02 00:00 UTC exclusive. Padding
covers the beginning/end of the local 2015 flight year. It writes the original
response to `data/raw/weather.csv` and its exact URL/parameters to
`data/raw/weather_source.json`. The source is an archive of observations with
limited quality control; further anomaly checks belong to Stage 2.

For manual download, open the portal, select the three stations below, the same
date range, UTC, routine reports only, comma-separated output, and the four
measurement fields below. Save the output with the `station,valid` header as
`data/raw/weather.csv`. The loader requires UTC timestamps and this IEM schema;
it deliberately does not accept the rejected weather file's unrelated schema.

| IEM station / flight IATA code | Airport | Configured IANA timezone |
| --- | --- | --- |
| ATL | Hartsfield–Jackson Atlanta International | America/New_York |
| JFK | John F. Kennedy International | America/New_York |
| LAX | Los Angeles International | America/Los_Angeles |

Station identifiers directly match the supplied IATA airport codes. Their metadata
can be checked in IEM's [GA_ASOS](https://mesonet.agron.iastate.edu/sites/networks.php?network=GA_ASOS),
[NY_ASOS](https://mesonet.agron.iastate.edu/sites/networks.php?network=NY_ASOS) and
[CA_ASOS](https://mesonet.agron.iastate.edu/sites/networks.php?network=CA_ASOS) station lists.
This is an explicitly limited three-hub weather subset for Stage 1. All flights
are ingested; weather missing at other airports remains missing.

| Source field | SQLite field | Unit / meaning |
| --- | --- | --- |
| station | airport_code | Airport station identifier |
| valid | observed_at_utc | UTC observation timestamp |
| tmpf | temperature_f | Degrees Fahrenheit |
| sknt | wind_speed_knots | Knots |
| p01i | precipitation_inches | Reported hourly precipitation, inches |
| vsby | visibility_miles | Statute miles |

`M` and empty measurements become NULL. Trace precipitation is requested as
0.0001 inches and is treated as reported precipitation. Units stay in their source
form; no unsupported humidity, cloud or pressure values are generated. Exact
duplicate reports are collapsed; conflicting reports at the same station/time fail
the weather primary key rather than selecting a measurement arbitrarily.

Scheduled departures at the three stations are converted from local time to UTC
with IANA timezone rules, including DST. `2400` becomes next-day midnight;
ambiguous/nonexistent DST wall times remain unmatched. The SQL join chooses the
latest observation at or before departure within 60 minutes, using a unique station
and timestamp. It neither rounds a future observation into an earlier hour nor
multiplies flights. Use `python -m src.queries` to inspect matched/unmatched counts.
Numeric October airport IDs remain unmatched until their crosswalk is verified.

## Local artifacts

`raw/` stores original inputs and download provenance. `processed/` stores generated
SQLite snapshots. Both are excluded from Git except `.gitkeep` placeholders.
Never replace the raw files with cleaned samples. The test fixtures are explicitly
synthetic, tiny temporary inputs used only to verify code behavior.

The inspected source snapshot has these SHA-256 hashes (replacement IEM weather,
not the rejected file). A later archive revision may produce different weather bytes.

| File | SHA-256 |
| --- | --- |
| flights.csv | `afa4e42188b113dd69427a3fbd00a4b6979c6235c866f963c2899d18a3403a83` |
| airports.csv | `23c4cea98c318225bd923b2068ead8af089845071f79fd9ea0037ba6a61cd4e2` |
| airlines.csv | `ec54f453260c2a46fc76d497ab0eb0a4c13724b566fba8a7ce3bb8ad712acca3` |
| weather.csv | `6aaa1e58e47c2d150c5ced68353b958b55771ccc0afd4c0792b0522594566579` |

## Stage 2 processed data and quality policies

Run `python -m src.processing` from the repository root. The processor reads SQLite
without changing it, writes date-aligned featured Parquet parts to
`processed/stage2/cleaned/`, and separately saves unresolved identifiers in
`processed/stage2/unresolved_airports/`. Small quality, audit and EDA tables and a
SHA-256 manifest are stored alongside them. All generated files are ignored by Git.
The executed `report.ipynb` displays those calculated tables and full-cohort plots.

Fresh attempts to retrieve these official BTS resources failed with connection resets:

- [Master Coordinate download page](https://www.transtats.bts.gov/DL_SelectFields.aspx?gnoyr_VQ=FLL).
- [Airport ID lookup download](https://www.transtats.bts.gov/Download_Lookup.asp?Y11x72=L_AIRPORT_ID).

The [official Master Coordinate field definitions](https://www.transtats.bts.gov/Fields.asp?gnoyr_VQ=FLL)
explain that airport attributes/codes can vary over time. A future crosswalk must
validate the effective dates covering October 2015, unique ID/code associations and
compatibility with the supplied IATA metadata; joining contemporary names alone is
insufficient. No unverified mapping or guessed city/coordinate match is used here.

Both original airport fields are retained. `airport_identifier_unresolved` marks
airport pairs lacking verified supplied IATA identifiers. Their `route` feature is
missing. They remain in the overall eligible cohort but do not enter identified
route rankings or the future prediction-feature selector. October exclusion from
route analysis is shown explicitly in the monthly route-coverage table.

Cancelled, diverted and unknown-target records remain in SQLite. Their exclusion
from the analytical cohort is counted sequentially in the cleaning audit. Unknown
weather/distance stay missing with indicators. Weather measurement sanity failures
are masked without dropping flights. Negative and extreme actual delays remain.
Exact duplicate checks compare all persisted flight fields except generated IDs;
conflicting substantive keys are flagged and retained.

The retrospective weather window remains the verified Stage 1 policy (latest prior
report, age <=60 minutes). It is not a forecast-time guarantee. The future model
cutoff is 30 minutes before scheduled departure; historical weather is excluded
from the prediction allowlist until real-time publication latency can be justified.
No statistical imputation, scaling, encoding or training occurs in Stage 2.

## Supplementary report analyses

The raw flight header also contains `AIR_SYSTEM_DELAY`, `SECURITY_DELAY`,
`AIRLINE_DELAY`, `LATE_AIRCRAFT_DELAY` and `WEATHER_DELAY`. These original fields
are allocated minutes reported after a disruption, not weather observations or
predeparture model inputs. They are not stored in the current SQLite schema.
`src/reporting.py` reads them in blocks of 100,000 rows, verifies source row IDs,
flight identities and outcomes against SQLite, then restricts cause summaries to
the actual cleaned eligible flight IDs. A changed or reordered source is rejected.
No schema migration or source mutation is required.

`report.ipynb` shows each cause field's availability and source-wide missingness,
registration coverage by outcome (including exactly 15 minutes), and observed
allocated-minute statistics for eligible flights delayed >15 minutes. Missing
allocations remain missing; means divide by recorded values and minute shares
use observed allocated minutes only. Multiple reasons can apply to one flight.
Airport and expanded weather tables read only needed columns of the existing
cleaned Parquet dataset. All analyses use complete applicable cohorts, without
sampling. Weather bins are fixed exploratory choices explained in the notebook;
neither missing reports nor missing measurements become good-weather observations.

## Report figures

`src/visualization.py` writes the report's figures at 300 dpi under
`processed/stage2/figures/`. PNG files remain ignored generated artifacts; executed
chart outputs are embedded in the existing `report.ipynb`. All charts use complete
applicable cohorts. Exact airline quartiles and Tukey whiskers read only airline
code and arrival delay from the existing cleaned Parquet parts. Individual outlier
markers are hidden for readability, while the report shows their counts and full
min/max; neither source rows nor cleaned observations are removed for plotting.
