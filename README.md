# Flight Delay Prediction System

Final exam project for Programming for Data Science (Python), Topic 1.  
Group 5: Attila Amaru Gridassov, Anna Yambayeva.

## Overview

This project analyzes 2015 US domestic flight delays and builds classification models to predict whether a flight will arrive more than 15 minutes late. The workflow starts with loading raw CSV files into a relational SQLite database, then runs SQL aggregations, Pandas/NumPy cleaning and EDA, visualizations, and scikit-learn pipelines.

Main research questions:

1. Which routes and airports have the highest delay rates?
2. Which departure hours and days of the week have the most delays?
3. How do weather conditions relate to arrival delays?
4. How well can machine learning predict delays over 15 minutes using only pre-departure schedule data?

## Data

- Flight, airline, and airport tables (`flights.csv`, `airlines.csv`, `airports.csv`) come from the [US DOT 2015 Flight Delays dataset on Kaggle](https://www.kaggle.com/datasets/usdot/flight-delays) (5,819,079 rows).
- Hourly UTC weather observations for ATL, JFK, and LAX are downloaded from [Iowa Environmental Mesonet (IEM)](https://mesonet.agron.iastate.edu/request/download.phtml).

Raw CSV files and generated database/Parquet files are ignored by Git. Instructions for downloading the files and schema details are in [data/README.md](data/README.md).

## Repository Structure

```text
.
├── data/
│   ├── raw/                 # Raw CSV files (local, ignored by Git)
│   ├── processed/           # SQLite DB, Parquet outputs, ML artifacts (ignored)
│   └── README.md            # Data download links and notes
├── src/
│   ├── database.py          # SQLite schema and CSV ingestion
│   ├── fetch_weather.py     # Script to download IEM weather data (ATL, JFK, LAX)
│   ├── queries.py           # SQL queries with JOIN, WHERE, and GROUP BY
│   ├── processing.py        # DataProcessor class for cleaning, features, and EDA
│   ├── reporting.py         # Additional EDA summaries and delay-cause tables
│   ├── visualization.py     # Matplotlib and Seaborn plotting functions
│   └── models.py            # ModelPipeline class for chronological split and ML
├── tests/                   # Unit and defensive tests (pytest)
├── report.ipynb             # Main analytical notebook
├── report.html              # Rendered HTML report
└── requirements.txt
```

## Setup

Python 3.10 or newer is required. From the project root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

On macOS/Linux, activate the environment with `source .venv/bin/activate`.

## Running the Project

1. Download `flights.csv`, `airlines.csv`, and `airports.csv` into `data/raw/` (see [data/README.md](data/README.md)), then download the weather file:
   ```shell
   python -m src.fetch_weather
   ```

2. Create the SQLite database (`data/processed/flights.sqlite3`) and run the SQL queries:
   ```shell
   python -m src.database
   python -m src.queries
   ```
   The database has four related tables (`airports`, `airlines`, `flights`, `weather`) with primary keys, foreign keys, and indexes.

3. Run data cleaning, feature engineering, and EDA tables:
   ```shell
   python -m src.processing
   ```

4. Train and compare the ML models:
   ```shell
   python -m src.models
   ```
   Data is split chronologically by flight date (70% train / 15% validation / 15% test) before scaling or encoding. Numeric and categorical preprocessing is handled by `ColumnTransformer` inside a scikit-learn `Pipeline`.

5. Run unit tests:
   ```shell
   pytest
   ```

6. Re-execute the notebook and render HTML:
   ```shell
   python -m jupyter nbconvert --to notebook --execute --inplace report.ipynb
   python -m jupyter nbconvert --to html report.ipynb
   ```
   You can also open `report.html` directly in a browser without running Python, since all tables and plots are embedded in the file.

## Main Results

- Out of 5,819,079 raw records, 5,714,008 non-cancelled, non-diverted flights with known arrival delays were analyzed (`is_delayed = arrival_delay > 15`).
- Among identified routes with at least 100 flights, `OAK -> IAH` had the highest delay rate (51.15%, n = 174). Among airports (n >= 100), PBG had the highest rate both as origin (31.65%) and destination (32.03%).
- Delays peak in the evening around 20:00 (25.52%, n = 253,612), on Thursdays (19.25%), and in June (22.73%).
- For the 626,643 flights matched with weather observations at ATL, JFK, and LAX (10.97% of eligible flights), the delay rate was 30.42% with reported precipitation vs. 16.22% without precipitation.
- On the chronological test set (790,756 flights), we compared Logistic Regression, Random Forest (ordinary and balanced), and a DummyClassifier baseline. Validation selected ordinary Logistic Regression, which reached ROC-AUC = 0.5932, Average Precision = 0.2302, and F1 = 0.3006 (at the validation threshold 0.2137).

## Notes and Limitations

- October 2015 records in the BTS dataset use numeric airport IDs instead of IATA codes. They are kept in the database as `BTS_ID` and excluded from identified route rankings and ML training.
- Weather observations only cover ATL, JFK, and LAX and are used in EDA rather than ML training, because historical archive timestamps do not guarantee real-time availability 30 minutes before departure.
- Predicting delays from schedule features alone (time, airline, route, distance) has limited accuracy, since operational factors like late-arriving aircraft are not available beforehand.
