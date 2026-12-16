"""Download real 2015 airport observations from Iowa Environmental Mesonet."""

import argparse
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
STATION_TIMEZONES = {
    "ATL": "America/New_York",
    "JFK": "America/New_York",
    "LAX": "America/Los_Angeles",
}


def download_weather(output_dir: Path) -> Path:
    """Save UTC routine METAR observations and the exact request provenance."""
    output_dir.mkdir(parents=True, exist_ok=True)
    parameters = {
        "station": list(STATION_TIMEZONES),
        "data": ["tmpf", "sknt", "p01i", "vsby"],
        "sts": "2014-12-31T00:00:00Z",
        "ets": "2016-01-02T00:00:00Z",
        "tz": "Etc/UTC",
        "format": "onlycomma",
        "latlon": "no",
        "missing": "M",
        "trace": "0.0001",
        "report_type": "3",
    }
    url = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?" + urlencode(
        parameters, doseq=True
    )
    destination = output_dir / "weather.csv"
    temporary = destination.with_suffix(".csv.tmp")
    try:
        with urlopen(url, timeout=180) as response:
            temporary.write_bytes(response.read())
        frame = pd.read_csv(temporary, comment="#")
        required = {"station", "valid", "tmpf", "sknt", "p01i", "vsby"}
        if frame.empty or not required.issubset(frame.columns):
            raise ValueError("IEM returned empty data or an unexpected CSV schema")
        if set(frame.station) != set(STATION_TIMEZONES):
            raise ValueError("IEM response does not cover all requested stations")
        temporary.replace(destination)
        (output_dir / "weather_source.json").write_text(
            json.dumps({"source": "IEM ASOS", "url": url,
                        "timezone": "UTC", "station_timezones": STATION_TIMEZONES},
                       indent=2) + "\n", encoding="utf-8"
        )
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def main() -> None:
    """Download the documented three-airport weather subset."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "data/raw")
    args = parser.parse_args()
    print(download_weather(args.output_dir))


if __name__ == "__main__":
    main()
