"""Reusable, validated Matplotlib/Seaborn figures for the analytical report."""

from pathlib import Path
from textwrap import fill

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import numpy as np
import pandas as pd
import seaborn as sns

from src.database import validate_positive_integer
from src.processing import _require_columns, _require_numeric

BLUE, ORANGE, GRAY = "#286492", "#B75224", "#777777"
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def set_report_style() -> None:
    """Use a consistent white background, readable fonts and restrained report palette."""
    sns.set_theme(style="whitegrid", context="notebook", palette=[BLUE, ORANGE, GRAY],
                  font="DejaVu Sans", font_scale=1.05, rc={
                      "figure.facecolor": "white", "axes.facecolor": "white",
                      "axes.spines.top": False, "axes.spines.right": False,
                      "grid.alpha": .2, "savefig.facecolor": "white",
                      "figure.dpi": 110, "savefig.dpi": 300})


def save_figure(figure: Figure, path: Path) -> Path:
    """Save a nonempty report figure at 300 dpi with all annotations inside its bounds."""
    if not isinstance(figure, Figure) or not figure.axes:
        raise ValueError("Expected a Matplotlib Figure containing at least one axes")
    path = Path(path)
    if path.suffix.lower() not in {".png", ".pdf", ".svg"}:
        raise ValueError("Figure filename must use .png, .pdf or .svg")
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    return path


def _finish(figure: Figure, output_path: Path | None) -> Figure:
    """Optionally save a figure while returning ownership to the calling notebook."""
    if output_path is not None:
        save_figure(figure, output_path)
    return figure


def _numeric_table(table: pd.DataFrame, columns: list[str]) -> None:
    """Reject empty, incomplete, missing and nonfinite numeric plot inputs."""
    _require_columns(table, columns, nonempty=True)
    _require_numeric(table, columns)
    if table[columns].isna().any().any():
        raise ValueError("Plot numeric columns must not contain missing values")


def _rate_table(table: pd.DataFrame, category: str) -> None:
    """Require unique categories, positive flight counts and meaningful percentages."""
    _require_columns(table, [category, "flight_count", "delay_rate_pct"], nonempty=True)
    _numeric_table(table, ["flight_count", "delay_rate_pct"])
    if table[category].isna().any() or table[category].duplicated().any():
        raise ValueError("Plot categories must be present and unique")
    if not (table.flight_count.gt(0) & table.flight_count.mod(1).eq(0)).all():
        raise ValueError("Plot flight counts must be positive integers")
    if not table.delay_rate_pct.between(0, 100).all():
        raise ValueError("Delay rates must be percentages between 0 and 100")


def plot_arrival_distribution(histogram: pd.DataFrame, *, output_path: Path | None = None) -> Figure:
    """Draw all precomputed full-range histogram bins, retaining early and extreme arrivals."""
    _numeric_table(histogram, ["bin_left", "bin_right", "flight_count"])
    if (histogram.flight_count.lt(0) | histogram.flight_count.mod(1).ne(0)).any() or histogram.flight_count.sum() <= 0:
        raise ValueError("Histogram counts must be nonnegative integers with a positive total")
    if not histogram.bin_left.lt(histogram.bin_right).all() or not np.allclose(
            histogram.bin_right.iloc[:-1], histogram.bin_left.iloc[1:]):
        raise ValueError("Histogram bins must have positive widths and contiguous increasing edges")
    fig, ax = plt.subplots(figsize=(11, 4.8), layout="constrained")
    edges = np.r_[histogram.bin_left, histogram.bin_right.iloc[-1]]
    ax.stairs(histogram.flight_count, edges, fill=True, color=BLUE, alpha=.85)
    ax.set_yscale("log")
    ax.axvline(15, color=ORANGE, linestyle="--", linewidth=1.8, label="Delayed target: >15 minutes")
    ax.set(title=f"Arrival delay distribution — all {int(histogram.flight_count.sum()):,} eligible flights",
           xlabel="Arrival delay (minutes)", ylabel="Number of flights (log scale)")
    ax.legend(loc="upper right", frameon=True)
    return _finish(fig, output_path)


def plot_airline_boxplot(statistics: pd.DataFrame, *, output_path: Path | None = None) -> Figure:
    """Render exact Tukey boxes; omit individual outlier markers, never source observations."""
    columns = ["flight_count", "q1", "median", "q3", "whislo", "whishi", "outside_whiskers_count"]
    _require_columns(statistics, ["airline_code", *columns], nonempty=True)
    _numeric_table(statistics, columns)
    if statistics.airline_code.isna().any() or not statistics.airline_code.is_unique:
        raise ValueError("Boxplot airline codes must be present and unique")
    if not (statistics.whislo.le(statistics.q1) & statistics.q1.le(statistics['median'])
            & statistics['median'].le(statistics.q3) & statistics.q3.le(statistics.whishi)).all():
        raise ValueError("Boxplot whiskers and quartiles must be ordered")
    if not (statistics.flight_count.gt(0) & statistics.flight_count.mod(1).eq(0)
            & statistics.outside_whiskers_count.between(0, statistics.flight_count)
            & statistics.outside_whiskers_count.mod(1).eq(0)).all():
        raise ValueError("Boxplot counts must be valid nonnegative integers")
    ordered = statistics.sort_values(["median", "airline_code"])
    boxes = [dict(label=f"{row.airline_code} (n={int(row.flight_count):,})", q1=row.q1, med=row.median,
                  q3=row.q3, whislo=row.whislo, whishi=row.whishi) for row in ordered.itertuples(index=False)]
    fig, ax = plt.subplots(figsize=(11, max(4.5, .42 * len(boxes) + 1.8)), layout="constrained")
    ax.bxp(boxes, orientation="horizontal", showfliers=False, patch_artist=True,
           boxprops={"facecolor": BLUE, "alpha": .65}, medianprops={"color": "#17222D", "linewidth": 1.8})
    ax.axvline(15, color=ORANGE, linestyle="--", linewidth=1.5, label="15-minute target boundary")
    ax.set(title="Arrival delays by airline — exact full-cohort quartiles",
           xlabel="Arrival delay (minutes); individual outlier markers hidden", ylabel="Airline code and eligible flight count")
    ax.legend(loc="lower right", frameon=True)
    return _finish(fig, output_path)


def plot_hourly_delay(hours: pd.DataFrame, overall_rate: float, *, output_path: Path | None = None) -> Figure:
    """Plot local departure-hour rates, the maximum and the full-cohort reference rate."""
    _rate_table(hours, "scheduled_hour")
    _numeric_table(hours, ["scheduled_hour"])
    if not (hours.scheduled_hour.between(0, 23) & hours.scheduled_hour.mod(1).eq(0)).all():
        raise ValueError("Scheduled departure hours must be integers in 0-23")
    if isinstance(overall_rate, bool) or not isinstance(overall_rate, (int, float)) or not np.isfinite(overall_rate) or not 0 <= overall_rate <= 100:
        raise ValueError("Overall delay rate must be a percentage between 0 and 100")
    ordered = hours.sort_values("scheduled_hour").reset_index(drop=True)
    peak = ordered.loc[ordered.delay_rate_pct.idxmax()]
    fig, ax = plt.subplots(figsize=(11, 4.8), layout="constrained")
    continuous = ordered.set_index("scheduled_hour").delay_rate_pct.reindex(range(24))
    ax.plot(continuous.index, continuous, marker="o", color=BLUE, label="Hour-specific delay rate")
    ax.axhline(overall_rate, color=GRAY, linestyle="--", label=f"All eligible flights: {overall_rate:.2f}%")
    ax.scatter([peak.scheduled_hour], [peak.delay_rate_pct], color=ORANGE, zorder=4)
    ax.annotate(f"Peak: {int(peak.scheduled_hour):02d}:00, {peak.delay_rate_pct:.2f}%\nn={int(peak.flight_count):,}",
                (peak.scheduled_hour, peak.delay_rate_pct), xytext=(0, 20), textcoords="offset points",
                ha="center", fontsize=10, color=ORANGE)
    ax.margins(y=.28)
    ax.set(title="Arrival delay rate by scheduled departure hour", xlabel="Scheduled departure hour (local time)",
           ylabel="Delayed flights (%)", xticks=range(24), xlim=(-.5, 23.5))
    ax.legend(loc="upper left", frameon=True)
    return _finish(fig, output_path)


def plot_weekday_hour_heatmap(pivot: pd.DataFrame, *, output_path: Path | None = None) -> Figure:
    """Draw the existing percentage pivot in Monday–Sunday order; unknown cells stay masked."""
    _require_columns(pivot, [], nonempty=True)
    if not pivot.index.is_unique or not pivot.columns.is_unique:
        raise ValueError("Heatmap weekdays and hours must be unique")
    if any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) or not 0 <= v <= 6 for v in pivot.index):
        raise ValueError("Heatmap weekday index must contain integers in 0-6")
    if any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) or not 0 <= v <= 23 for v in pivot.columns):
        raise ValueError("Heatmap hour columns must contain integers in 0-23")
    _require_numeric(pivot, list(pivot.columns))
    values = pivot.to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(values).any() or ((values[np.isfinite(values)] < 0) | (values[np.isfinite(values)] > 100)).any():
        raise ValueError("Heatmap needs at least one known percentage and all rates must be in 0-100")
    ordered = pivot.reindex(index=range(7), columns=range(24)).astype(float)
    fig, ax = plt.subplots(figsize=(12, 4.8), layout="constrained")
    sns.heatmap(ordered, ax=ax, cmap=sns.light_palette(ORANGE, as_cmap=True), mask=ordered.isna(),
                vmin=0, vmax=max(1, float(np.nanmax(values))), linewidths=.15,
                xticklabels=range(24), yticklabels=WEEKDAYS, cbar_kws={"label": "Delay rate (%)"})
    ax.set(title="Arrival delay rate by service-date weekday and departure hour",
           xlabel="Departure hour (local time)", ylabel="Day of week")
    ax.tick_params(axis="y", rotation=0)
    return _finish(fig, output_path)


def plot_performance(table: pd.DataFrame, category: str, title: str, *, min_flights: int = 1,
                     top_n: int | None = None, output_path: Path | None = None) -> Figure:
    """Compare sorted airport/airline rates, annotating both percentages and eligible counts."""
    _rate_table(table, category)
    validate_positive_integer(min_flights, "min_flights")
    if top_n is not None:
        validate_positive_integer(top_n, "top_n")
    selected = table.loc[table.flight_count.ge(min_flights)].sort_values(
        ["delay_rate_pct", "flight_count", category], ascending=[False, False, True])
    if top_n is not None:
        selected = selected.head(top_n)
    if selected.empty:
        raise ValueError("No categories meet the minimum flight-count threshold")
    chart = selected.iloc[::-1]
    fig, ax = plt.subplots(figsize=(11, max(4.5, .42 * len(chart) + 1.4)), layout="constrained")
    bars = ax.barh(chart[category].astype(str), chart.delay_rate_pct, color=BLUE)
    ax.bar_label(bars, labels=[f"{r.delay_rate_pct:.2f}%  |  n={int(r.flight_count):,}" for r in chart.itertuples()],
                 padding=5, fontsize=10)
    ax.set(title=title, xlabel="Delayed flights (%)", ylabel=category.replace("_", " ").title())
    ax.set_xlim(0, max(1, chart.delay_rate_pct.max()) * 1.48)
    return _finish(fig, output_path)


def plot_routes(routes: pd.DataFrame, min_flights: int = 100, *, output_path: Path | None = None) -> Figure:
    """Rank only identified IATA pairs; exclude unresolved numeric airport identifiers."""
    validate_positive_integer(min_flights, "min_flights")
    _rate_table(routes, "route")
    identified = routes.loc[routes.route.astype("string").str.fullmatch(r"[A-Z]{3} -> [A-Z]{3}")]
    return plot_performance(identified, "route",
        f"Top 10 identified routes by delay rate\nMinimum n={min_flights:,}; October BTS IDs excluded",
        min_flights=min_flights, top_n=10, output_path=output_path)


def plot_weather_comparisons(table: pd.DataFrame, *, output_path: Path | None = None) -> Figure:
    """Compare actual matched-flight weather groups; keep unknown measurements explicit."""
    _require_columns(table, ["airport", "weather_variable", "weather_category", "unit"], nonempty=True)
    if not table.airport.isin(["ALL matched airports", "ATL", "JFK", "LAX"]).all():
        raise ValueError("Weather charts support only the documented ATL/JFK/LAX observation cohort")
    variables = {"precipitation_inches": "Reported hourly precipitation", "visibility_miles": "Visibility",
                 "wind_speed_knots": "Wind speed", "temperature_f": "Temperature"}
    pooled = table.loc[table.airport.eq("ALL matched airports")]
    parts = []
    for name, label in variables.items():
        subset = pooled.loc[pooled.weather_variable.eq(name)]
        _rate_table(subset, "weather_category")
        if subset.unit.isna().any() or subset.unit.nunique() != 1:
            raise ValueError("Each weather variable must have exactly one known measurement unit")
        parts.append((label, subset))
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), layout="constrained")
    for ax, (label, subset) in zip(axes.flat, parts):
        colors = [GRAY if category == "Unknown measurement" else BLUE for category in subset.weather_category]
        bars = ax.bar(range(len(subset)), subset.delay_rate_pct, color=colors)
        ax.bar_label(bars, labels=[f"{r.delay_rate_pct:.2f}%\nn={int(r.flight_count):,}" for r in subset.itertuples()],
                     padding=4, fontsize=9)
        ax.set(title=label, xlabel=f"Observed category ({subset.unit.iloc[0]})", ylabel="Delayed flights (%)",
               xticks=range(len(subset)), xticklabels=[fill(str(v), 17) for v in subset.weather_category])
        ax.margins(y=.28)
    fig.suptitle("Weather and arrival delays — matched flights at ATL/JFK/LAX only", fontsize=14)
    return _finish(fig, output_path)


def plot_delay_reasons(summary: pd.DataFrame, *, output_path: Path | None = None) -> Figure:
    """Show shares of observed allocated cause minutes, not shares of all flights."""
    _require_columns(summary, ["reason", "total_recorded_minutes"], nonempty=True)
    _require_numeric(summary, ["total_recorded_minutes"])
    if summary.reason.isna().any() or not summary.reason.is_unique:
        raise ValueError("Delay-reason labels must be present and unique")
    known = summary.loc[summary.total_recorded_minutes.notna()].copy()
    if known.empty or known.total_recorded_minutes.lt(0).any() or known.total_recorded_minutes.sum() <= 0:
        raise ValueError("Delay-reason chart needs nonnegative allocations with a positive recorded total")
    known["share"] = 100 * known.total_recorded_minutes / known.total_recorded_minutes.sum()
    known = known.sort_values(["share", "reason"])
    fig, ax = plt.subplots(figsize=(11, 4.8), layout="constrained")
    bars = ax.barh(known.reason.str.replace("_", " ").str.title(), known.share, color=BLUE)
    ax.bar_label(bars, labels=[f"{r.share:.2f}% | {r.total_recorded_minutes / 1e6:.2f} million min" for r in known.itertuples()],
                 padding=5, fontsize=10)
    ax.set(title="Reported delay causes — eligible arrivals delayed >15 minutes",
           xlabel="Share of observed allocated cause minutes (%)", ylabel="Reported delay reason")
    ax.set_xlim(0, max(1, known.share.max()) * 1.65)
    return _finish(fig, output_path)


def plot_confusion_matrices(matrices: dict[str, np.ndarray], *, output_path: Path | None = None) -> Figure:
    """Compare standard-threshold test errors with explicit true/predicted class axes."""
    if not matrices:
        raise ValueError("At least one confusion matrix is required")
    for matrix in matrices.values():
        values = np.asarray(matrix)
        if values.shape != (2, 2) or not np.isfinite(values).all() or (values < 0).any() or (values % 1 != 0).any() or values.sum() <= 0:
            raise ValueError("Confusion matrices must be 2x2 nonnegative counts with a positive total")
    fig, axes = plt.subplots(1, len(matrices), figsize=(6.5 * len(matrices), 5),
                             squeeze=False, layout="constrained")
    for ax, (name, matrix) in zip(axes.flat, matrices.items()):
        annotations = np.array([[f"TN\n{matrix[0, 0]:,}", f"FP\n{matrix[0, 1]:,}"],
                                [f"FN\n{matrix[1, 0]:,}", f"TP\n{matrix[1, 1]:,}"]])
        sns.heatmap(matrix, annot=annotations, fmt="", cmap="Blues", cbar=False, ax=ax,
                    xticklabels=["Not delayed", "Delayed"], yticklabels=["Not delayed", "Delayed"])
        ax.set(title=fill(name, 30) + "\nTest flights; threshold = 0.5",
               xlabel="Predicted class", ylabel="Actual class")
        ax.tick_params(axis="y", rotation=0)
    return _finish(fig, output_path)


def plot_classification_curves(curves: dict, metrics: pd.DataFrame, prevalence: float,
                               *, output_path: Path | None = None) -> Figure:
    """Show ROC and precision–recall probabilities with chance/prevalence references."""
    _numeric_table(metrics, ["roc_auc", "average_precision"])
    _require_columns(metrics, ["model"], nonempty=True)
    if not metrics.model.is_unique or not curves or not 0 < prevalence < 1:
        raise ValueError("Unique model curves and a prevalence strictly inside (0,1) are required")
    for name, curve in curves.items():
        if name not in set(metrics.model):
            raise ValueError("Every curve requires a corresponding metrics row")
        for x, y in [("fpr", "tpr"), ("recall", "precision")]:
            a, b = np.asarray(curve[x]), np.asarray(curve[y])
            if a.ndim != 1 or a.shape != b.shape or len(a) < 2 or not np.isfinite([a, b]).all() or not ((0 <= a) & (a <= 1) & (0 <= b) & (b <= 1)).all():
                raise ValueError("Curves require matching finite coordinates in [0,1]")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4), layout="constrained")
    for name, curve in curves.items():
        color = GRAY if name == "Dummy" else BLUE if name.startswith("Logistic") else ORANGE
        row = metrics.set_index("model").loc[name]
        label = name.replace("Logistic Regression", "LR").replace("Random Forest", "RF")
        axes[0].plot(curve["fpr"], curve["tpr"], color=color, label=f"{label}: AUC={row.roc_auc:.3f}")
        axes[1].plot(curve["recall"], curve["precision"], color=color, label=f"{label}: AP={row.average_precision:.3f}")
    axes[0].plot([0, 1], [0, 1], "--", color=GRAY, label="Chance ranking")
    axes[1].axhline(prevalence, linestyle="--", color=GRAY, label=f"Prevalence={prevalence:.3f}")
    axes[0].set(title="ROC curves — full chronological test set", xlabel="False positive rate", ylabel="True positive rate (recall)")
    axes[1].set(title="Precision–recall curves — delayed class", xlabel="Recall", ylabel="Precision")
    for ax in axes:
        ax.set(xlim=(0, 1), ylim=(0, 1.02))
        ax.legend(loc="lower right" if ax is axes[0] else "upper right", fontsize=9, frameon=True)
    return _finish(fig, output_path)


def plot_model_metrics(metrics: pd.DataFrame, *, output_path: Path | None = None) -> Figure:
    """Compare bounded positive-class metrics at the conventional 0.5 threshold."""
    columns = ["accuracy", "precision", "recall", "f1", "roc_auc", "average_precision"]
    _numeric_table(metrics, columns)
    _require_columns(metrics, ["model"], nonempty=True)
    if not metrics.model.is_unique or not metrics[columns].ge(0).all().all() or not metrics[columns].le(1).all().all():
        raise ValueError("Unique models and metrics in [0,1] required")
    fig, ax = plt.subplots(figsize=(12, 5.5), layout="constrained")
    x = np.arange(len(columns))
    width = .8 / len(metrics)
    for i, row in enumerate(metrics.itertuples(index=False)):
        ax.bar(x - .4 + width * (i + .5), [getattr(row, c) for c in columns], width=width,
               label=row.model, color=[GRAY, BLUE, ORANGE][i % 3])
    ax.set(title="Model comparison — identical full test set, threshold = 0.5",
           ylabel="Metric value (0–1)", xlabel="Evaluation metric", ylim=(0, 1.15),
           xticks=x, xticklabels=["Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "Average\nPrecision"])
    ax.legend(loc="upper center", ncol=min(3, len(metrics)), fontsize=9, frameon=True)
    return _finish(fig, output_path)


def plot_feature_effects(effects: dict[str, pd.DataFrame], *, output_path: Path | None = None) -> Figure:
    """Display mapped LR coefficients and RF impurity importances without causal claims."""
    if not effects or set(effects) != {"Logistic Regression", "Random Forest"}:
        raise ValueError("Both Logistic Regression and Random Forest feature tables are required")
    for table in effects.values():
        _numeric_table(table, ["value"])
        _require_columns(table, ["feature"], nonempty=True)
        if table.feature.isna().any() or not table.feature.is_unique:
            raise ValueError("Feature names must be known and unique")
    fig, axes = plt.subplots(1, 2, figsize=(15, 8.5), layout="constrained")
    for ax, (family, table) in zip(axes, effects.items()):
        part = table.head(12).iloc[::-1]
        labels = part.feature.str.replace("categorical__", "", regex=False).str.replace("numeric__", "", regex=False)
        ax.barh(labels, part.value, color=[ORANGE if value < 0 else BLUE for value in part.value])
        ax.axvline(0, color=GRAY, linewidth=.8)
        ax.set(title=family + " — top absolute effects", ylabel="Transformed training feature",
               xlabel="Log-odds coefficient" if family == "Logistic Regression" else "Impurity importance (share)")
        ax.tick_params(axis="y", labelsize=9)
    fig.suptitle("Predictive associations; correlated features and category frequency affect rankings")
    return _finish(fig, output_path)
