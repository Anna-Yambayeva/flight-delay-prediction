"""Verify chart values, labels, figure export and invalid-input protection headlessly."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import numpy as np
import pandas as pd
from PIL import Image
import pytest

from src.processing import DataProcessor
from src.reporting import airline_boxplot_statistics, WEATHER_UNITS
from src.visualization import (set_report_style, save_figure, plot_arrival_distribution,
    plot_airline_boxplot, plot_hourly_delay, plot_weekday_hour_heatmap, plot_performance,
    plot_routes, plot_weather_comparisons, plot_delay_reasons)


@pytest.fixture(autouse=True)
def figure_cleanup():
    """Keep figure resources isolated even when a plot-input test raises an error."""
    set_report_style()
    yield
    plt.close("all")


@pytest.fixture
def rates() -> pd.DataFrame:
    """Give distinct categories known counts, percentages and an unresolved route."""
    return pd.DataFrame({"route": ["LAX -> JFK", "JFK -> LAX", "12345 -> JFK"],
        "flight_count": [200, 100, 300], "delay_rate_pct": [25., 10., 99.]})


@pytest.fixture
def weather() -> pd.DataFrame:
    """Create actual-matched cohort summaries with a separately identified unknown reading."""
    return pd.DataFrame([{"airport": "ALL matched airports", "weather_variable": variable,
        "weather_category": category, "unit": unit, "flight_count": count, "delay_rate_pct": rate}
        for variable, unit in WEATHER_UNITS.items()
        for category, count, rate in [("Known group", 100, 20.), ("Unknown measurement", 5, 40.)]])


def test_histogram_preserves_counts_and_target_boundary() -> None:
    """Retain negative and positive bins with the exact 15-minute marker."""
    table = pd.DataFrame({"bin_left": [-20, 0, 20], "bin_right": [0, 20, 40], "flight_count": [4, 6, 2]})
    original = table.copy(deep=True)
    fig = plot_arrival_distribution(table)
    ax = fig.axes[0]
    assert ax.get_xlabel() == "Arrival delay (minutes)"
    assert ax.get_yscale() == "log"
    assert ax.lines[0].get_xdata() == [15, 15]
    assert '12 eligible flights' in ax.get_title()
    pd.testing.assert_frame_equal(table, original)


def test_exact_boxplot_statistics_keep_outliers(tmp_path: Path) -> None:
    """Exact quartiles include every observation; extreme values remain on disk and in counts."""
    directory = tmp_path / "report"
    (directory / "cleaned").mkdir(parents=True)
    path = directory / "cleaned" / "part.parquet"
    pd.DataFrame({"airline_code": ["AA"] * 5, "arrival_delay": [-10, 0, 5, 10, 1000]}).to_parquet(path)
    before = path.read_bytes()
    stats = airline_boxplot_statistics(DataProcessor(output_dir=directory))
    row = stats.iloc[0]
    assert [row.q1, row['median'], row.q3, row.whislo, row.whishi] == [0, 5, 10, -10, 10]
    assert row.flight_count == 5 and row.outside_whiskers_count == 1 and row['max'] == 1000
    assert path.read_bytes() == before
    figure = plot_airline_boxplot(stats)
    assert 'n=5' in figure.axes[0].get_yticklabels()[0].get_text()
    assert 'outlier markers hidden' in figure.axes[0].get_xlabel()


def test_hourly_reference_and_peak() -> None:
    """The maximum and global reference line reflect the supplied percentages."""
    hours = pd.DataFrame({"scheduled_hour": [20, 8], "flight_count": [100, 300],
                          "delay_rate_pct": [30., 10.]}, index=[5, 5])
    fig = plot_hourly_delay(hours, 15.)
    ax = fig.axes[0]
    assert np.allclose(ax.lines[1].get_ydata(), [15., 15.])
    assert '20:00, 30.00%' in ax.texts[0].get_text()
    assert list(ax.collections[0].get_offsets()[0]) == [20, 30]


def test_heatmap_orders_weekdays_and_masks_unknown() -> None:
    """Reorder an unsorted pivot, displaying missing combinations as masked cells."""
    pivot = pd.DataFrame([[25., np.nan], [10., 15.]], index=[6, 0], columns=[20, 8])
    fig = plot_weekday_hour_heatmap(pivot)
    ax = fig.axes[0]
    assert [t.get_text() for t in ax.get_yticklabels()] == [
        'Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    matrix = ax.collections[0].get_array().reshape(7, 24)
    assert matrix[0, 8] == 15 and matrix[6, 20] == 25
    assert np.ma.getmaskarray(matrix)[1, 8]


def test_route_threshold_numeric_exclusion_and_counts(rates: pd.DataFrame) -> None:
    """Exclude raw BTS routes and apply the configured count threshold before ranking."""
    figure = plot_routes(rates, min_flights=150)
    ax = figure.axes[0]
    assert [t.get_text() for t in ax.get_yticklabels()] == ['LAX -> JFK']
    assert ax.patches[0].get_width() == 25
    assert 'n=200' in ax.texts[0].get_text()


def test_performance_sorting(rates: pd.DataFrame) -> None:
    """Show the largest rates at the top with both counts and percentage annotations."""
    fig = plot_performance(rates, 'route', 'Comparison', top_n=2)
    assert [p.get_width() for p in fig.axes[0].patches] == [25., 99.]
    assert '99.00%' in fig.axes[0].texts[1].get_text()


def test_weather_groups_keep_unknown(weather: pd.DataFrame) -> None:
    """Every weather panel retains unknown measurements instead of relabeling them as benign."""
    fig = plot_weather_comparisons(weather)
    assert len(fig.axes) == 4
    for ax in fig.axes:
        assert [p.get_height() for p in ax.patches] == [20., 40.]
        assert 'Unknown measurement' in [' '.join(t.get_text().split()) for t in ax.get_xticklabels()]
        assert any('n=5' in t.get_text() for t in ax.texts)


def test_reason_denominator_uses_observed_minutes() -> None:
    """Allocated-minute shares exclude missing totals rather than treating them as observed zeros."""
    summary = pd.DataFrame({'reason': ['AIRLINE_DELAY', 'WEATHER_DELAY', 'SECURITY_DELAY'],
                            'total_recorded_minutes': [75., 25., np.nan]})
    fig = plot_delay_reasons(summary)
    assert [p.get_width() for p in fig.axes[0].patches] == [25., 75.]
    assert 'observed allocated cause minutes' in fig.axes[0].get_xlabel()


def test_png_export_uses_300_dpi(tmp_path: Path, rates: pd.DataFrame) -> None:
    """Save readable white-background PNGs at the required print resolution."""
    path = tmp_path / 'figures' / 'test.png'
    fig = plot_routes(rates, output_path=path)
    assert isinstance(fig, Figure)
    with Image.open(path) as image:
        assert image.info['dpi'] == pytest.approx((300, 300), abs=.1)
        assert image.width > 2500 and image.height > 1000
    assert tuple(fig.get_facecolor()) == (1., 1., 1., 1.)


@pytest.mark.parametrize('function', [plot_arrival_distribution, plot_airline_boxplot,
    plot_weekday_hour_heatmap, plot_routes, plot_weather_comparisons, plot_delay_reasons])
@pytest.mark.parametrize('invalid', [None, pd.DataFrame()])
def test_invalid_or_empty_frames(function, invalid) -> None:
    """All specialized plotting entry points reject invalid frames before creating figures."""
    with pytest.raises(ValueError):
        function(invalid)
    assert not plt.get_fignums()


@pytest.mark.parametrize('change', ['missing_column', 'negative_count', 'fractional_count', 'rate_range', 'duplicate'])
def test_bad_performance_inputs(rates: pd.DataFrame, change: str) -> None:
    """Do not render invalid rates or misleading denominators."""
    if change == 'missing_column':
        rates = rates.drop(columns='flight_count')
    elif change == 'negative_count':
        rates.loc[0, 'flight_count'] = -1
    elif change == 'fractional_count':
        rates['flight_count'] = [1.5, 100, 300]
    elif change == 'rate_range':
        rates.loc[0, 'delay_rate_pct'] = 110
    else:
        rates.loc[1, 'route'] = rates.loc[0, 'route']
    with pytest.raises(ValueError):
        plot_performance(rates, 'route', 'Invalid comparison')


def test_invalid_hour_reference_and_threshold(rates: pd.DataFrame) -> None:
    """Validate plot parameters and hours without relying on assertions."""
    hours = rates.rename(columns={'route': 'scheduled_hour'})
    hours['scheduled_hour'] = [24, 1, 2]
    with pytest.raises(ValueError, match='0-23'):
        plot_hourly_delay(hours, 15)
    hours['scheduled_hour'] = [0, 1, 2]
    with pytest.raises(ValueError, match='Overall delay rate'):
        plot_hourly_delay(hours, np.nan)
    with pytest.raises(ValueError, match='positive integer'):
        plot_routes(rates, min_flights=True)
    with pytest.raises(ValueError, match='minimum flight-count'):
        plot_routes(rates, min_flights=1000)


def test_bad_histogram_edges_and_heatmap_values() -> None:
    """Reject inconsistent bins and out-of-range pivot percentages."""
    with pytest.raises(ValueError, match='contiguous'):
        plot_arrival_distribution(pd.DataFrame({'bin_left': [0, 20], 'bin_right': [10, 30], 'flight_count': [1, 2]}))
    with pytest.raises(ValueError, match='0-100'):
        plot_weekday_hour_heatmap(pd.DataFrame([[101.]], index=[0], columns=[0]))
    with pytest.raises(ValueError, match='at least one known'):
        plot_weekday_hour_heatmap(pd.DataFrame([[np.nan]], index=[0], columns=[0]))


def test_unsupported_weather_cohort(weather: pd.DataFrame) -> None:
    """A weather chart cannot silently expand beyond the documented observed airports."""
    weather.loc[0, 'airport'] = 'ORD'
    with pytest.raises(ValueError, match='ATL/JFK/LAX'):
        plot_weather_comparisons(weather)


def test_invalid_boxplot_and_reason_values() -> None:
    """Box order and observed allocation totals must be meaningful."""
    box = pd.DataFrame({'airline_code': ['AA'], 'flight_count': [5], 'q1': [5], 'median': [1],
        'q3': [10], 'whislo': [0], 'whishi': [12], 'outside_whiskers_count': [0]})
    with pytest.raises(ValueError, match='ordered'):
        plot_airline_boxplot(box)
    with pytest.raises(ValueError, match='positive recorded total'):
        plot_delay_reasons(pd.DataFrame({'reason': ['AIRLINE_DELAY'], 'total_recorded_minutes': [np.nan]}))


def test_invalid_export(tmp_path: Path) -> None:
    """Reject incorrect figure objects and unsupported output formats explicitly."""
    with pytest.raises(ValueError, match='Matplotlib Figure'):
        save_figure(None, tmp_path / 'bad.png')
    fig, _ = plt.subplots()
    with pytest.raises(ValueError, match='filename'):
        save_figure(fig, tmp_path / 'bad.txt')
