"""Chronological, leakage-guarded classification of eligible future flight delays.

Run ``python -m src.models`` after DataProcessor. Only training is sampled; all
validation/test rows are retained and probability prediction is batched. Generated
models and results stay outside Git in data/processed/stage6.
"""

import argparse
from dataclasses import dataclass
import hashlib
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.database import PROJECT_ROOT, validate_positive_integer
from src.processing import (DataProcessor, EXCLUDED_PREDICTION_FEATURES,
                            PREDICTION_FEATURES, _file_hash, _require_columns)

NUMERIC_FEATURES = ["scheduled_hour", "day_of_week", "month", "is_weekend",
                    "distance", "distance_missing"]
CATEGORICAL_FEATURES = [c for c in PREDICTION_FEATURES if c not in NUMERIC_FEATURES]
IDENTITY_COLUMNS = ["flight_id", "flight_date", "is_delayed"]
CHECK_COLUMNS = ["airport_identifier_unresolved", "arrival_delay", "cancelled", "diverted"]


def prepare_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalize nullable values without learning statistics; reject any extra input.

    Category conversion interns repeated strings to reduce temporary memory. Its
    codes are never used as model values: the training Pipeline learns its own OHE.
    """
    _require_columns(frame, PREDICTION_FEATURES, nonempty=True)
    if set(frame.columns) != set(PREDICTION_FEATURES):
        raise ValueError("X must contain exactly PREDICTION_FEATURES; extra/leaking features rejected")
    if set(frame.columns) & EXCLUDED_PREDICTION_FEATURES:
        raise ValueError("Forbidden prediction feature")
    assert not set(frame.columns) & EXCLUDED_PREDICTION_FEATURES
    result = pd.DataFrame(index=frame.index)
    for name in NUMERIC_FEATURES:
        try:
            result[name] = pd.to_numeric(frame[name], errors="raise").astype("float64")
        except (TypeError, ValueError) as error:
            raise ValueError(f"Feature {name} must be numeric or missing") from error
        if np.isinf(result[name]).any():
            raise ValueError(f"Feature {name} contains infinity")
    for name in CATEGORICAL_FEATURES:
        result[name] = frame[name].astype("string").astype("category").astype(object)
        result[name] = result[name].where(pd.notna(result[name]), np.nan)
    return result[PREDICTION_FEATURES]


def classification_metrics(y: np.ndarray, probabilities: np.ndarray,
                           threshold: float = .5) -> dict[str, float]:
    """Measure positive-class performance from probabilities, including safe zero recall.

    ROC-AUC is undefined for a one-class evaluation cohort and is reported as NaN;
    Average Precision is also NaN when there are no positive observations.
    """
    try:
        y, probabilities = np.asarray(y, dtype=float), np.asarray(probabilities, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError("Labels/probabilities must be numeric vectors") from error
    if y.ndim != 1 or probabilities.shape != y.shape or not len(y):
        raise ValueError("Nonempty matching one-dimensional labels/probabilities required")
    if not np.isin(y, [0, 1]).all() or not np.isfinite(probabilities).all() or not ((0 <= probabilities) & (probabilities <= 1)).all():
        raise ValueError("Labels must be binary and probabilities finite in [0,1]")
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float, np.number)) or not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Threshold must be in [0,1]")
    prediction = probabilities >= threshold
    return {"accuracy": accuracy_score(y, prediction),
            "precision": precision_score(y, prediction, zero_division=0),
            "recall": recall_score(y, prediction, zero_division=0),
            "f1": f1_score(y, prediction, zero_division=0),
            "roc_auc": roc_auc_score(y, probabilities) if len(np.unique(y)) == 2 else np.nan,
            "average_precision": average_precision_score(y, probabilities) if y.sum() else np.nan}


def validation_threshold(y: np.ndarray, probabilities: np.ndarray) -> float:
    """Choose maximum validation F1, resolving ties toward the higher threshold."""
    classification_metrics(y, probabilities)
    if len(np.unique(y)) != 2:
        raise ValueError("Threshold selection requires both validation classes")
    precision, recall, thresholds = precision_recall_curve(y, probabilities)
    f1 = np.divide(2 * precision[:-1] * recall[:-1], precision[:-1] + recall[:-1],
                   out=np.zeros(len(thresholds)), where=(precision[:-1] + recall[:-1]) > 0)
    return float(thresholds[np.flatnonzero(f1 == f1.max())[-1]])


@dataclass
class FlightSplit:
    """Keep identities and labels alongside a split, never among its predictive features."""

    frame: pd.DataFrame

    @property
    def y(self) -> np.ndarray:
        """Return known binary labels without exposing them to preprocessing."""
        return self.frame.is_delayed.to_numpy(dtype=np.int8)


class ModelPipeline:
    """Own day-level splitting, training-only preprocessing and validation selection."""

    def __init__(self, processor: DataProcessor | None = None, *, max_train_rows: int = 500_000,
                 random_state: int = 42, n_estimators: int = 60,
                 max_depth: int = 16, min_samples_leaf: int = 40, n_jobs: int = 2) -> None:
        """Bound fitting resources while retaining complete validation/test populations."""
        for value, name in [(max_train_rows, "max_train_rows"), (n_estimators, "n_estimators"),
                            (max_depth, "max_depth"), (min_samples_leaf, "min_samples_leaf"),
                            (n_jobs, "n_jobs")]:
            validate_positive_integer(value, name)
        if isinstance(random_state, bool) or not isinstance(random_state, int) or random_state < 0:
            raise ValueError("random_state must be a nonnegative integer")
        self.processor = processor or DataProcessor()
        self.config = dict(max_train_rows=max_train_rows, random_state=random_state,
                           n_estimators=n_estimators, max_depth=max_depth,
                           min_samples_leaf=min_samples_leaf, n_jobs=n_jobs)
        self.models: dict[str, Pipeline] = {}
        self.splits: dict[str, FlightSplit] = {}
        self.selected: dict[str, str] = {}
        self.thresholds: dict[str, float] = {}
        self.fit_seconds: dict[str, float] = {}

    @staticmethod
    def _validate_cohort(frame: pd.DataFrame) -> None:
        """Require eligible, unique, identified flights and the original strict target."""
        _require_columns(frame, [*IDENTITY_COLUMNS, *CHECK_COLUMNS], nonempty=True)
        if (not pd.api.types.is_numeric_dtype(frame.flight_id) or frame.flight_id.isna().any()
                or not frame.flight_id.is_unique or not frame.flight_id.gt(0).all()
                or not frame.flight_id.mod(1).eq(0).all()):
            raise ValueError("flight_id must be present, positive and unique")
        if frame.flight_date.isna().any() or not pd.api.types.is_datetime64_any_dtype(frame.flight_date):
            raise ValueError("flight_date must contain known datetime values")
        if not frame.flight_date.eq(frame.flight_date.dt.normalize()).all():
            raise ValueError("flight_date must be a service date at midnight, not a timestamp")
        if frame.airport_identifier_unresolved.isna().any() or frame.airport_identifier_unresolved.any():
            raise ValueError("Unresolved airports must be excluded using DataProcessor policy")
        if frame[["cancelled", "diverted", "arrival_delay", "is_delayed"]].isna().any().any():
            raise ValueError("Missing outcomes cannot enter supervised learning")
        if not frame.cancelled.eq(0).all() or not frame.diverted.eq(0).all():
            raise ValueError("Cancelled/diverted flights cannot enter supervised learning")
        if not pd.api.types.is_numeric_dtype(frame.arrival_delay) or not np.isfinite(frame.arrival_delay.to_numpy(dtype=float)).all():
            raise ValueError("Arrival outcomes must be finite numeric measurements")
        if not frame.is_delayed.isin([0, 1]).all() or not frame.is_delayed.eq(frame.arrival_delay.gt(15)).all():
            raise ValueError("is_delayed must equal arrival_delay > 15")

    def load_data(self) -> pd.DataFrame:
        """Scan only audit columns to count full eligible days without loading all X.

        A second projected scan loads only the selected training sample and complete
        holdouts. Original Parquet and SQLite snapshots are never modified.
        """
        self.processor.load_results()
        self.dataset = ds.dataset(self.processor.output_dir / "cleaned", format="parquet")
        days = []
        self.excluded_unresolved = 0
        # Part IDs are validated by DataProcessor; a bitset keeps global uniqueness
        # checks bounded (~6 MB), rather than allocating millions of Python ints.
        maximum_id = int(self.dataset.to_table(columns=["flight_id"]).column(0).to_numpy().max())
        used = np.zeros(maximum_id + 1, dtype=bool)
        for batch in self.dataset.scanner(columns=IDENTITY_COLUMNS + CHECK_COLUMNS,
                                          batch_size=100_000).to_batches():
            frame = batch.to_pandas()
            self.excluded_unresolved += int(frame.airport_identifier_unresolved.sum())
            frame = frame.loc[~frame.airport_identifier_unresolved].copy()
            if frame.empty:
                continue
            self._validate_cohort(frame)
            ids = frame.flight_id.to_numpy(dtype=np.int64)
            if used[ids].any():
                raise ValueError("Duplicate flight_id across cleaned partitions")
            used[ids] = True
            days.append(frame.groupby("flight_date").agg(flight_count=("is_delayed", "size"),
                                                          delayed_count=("is_delayed", "sum")))
        if not days:
            raise ValueError("No identified eligible flights")
        self.daily_counts = pd.concat(days).groupby(level=0).sum().sort_index()
        return self.daily_counts.copy()

    def split_data(self, frame: pd.DataFrame | None = None) -> dict[str, FlightSplit]:
        """Split complete service dates near cumulative 70/85%; sample training afterward.

        Passing a small cleaned frame supports unit tests. The production path scans
        existing Parquet twice, so millions of unused training rows never occupy RAM.
        """
        if frame is not None:
            self._validate_cohort(frame)
            self.daily_counts = frame.groupby("flight_date").agg(
                flight_count=("is_delayed", "size"), delayed_count=("is_delayed", "sum")).sort_index()
            self.excluded_unresolved = 0
        elif not hasattr(self, "daily_counts"):
            self.load_data()
        daily = self.daily_counts
        if len(daily) < 3:
            raise ValueError("At least three distinct flight dates are required")
        cumulative = daily.flight_count.cumsum().to_numpy()
        n_days = len(daily)
        first = int(np.argmin(abs(cumulative[:-2] - cumulative[-1] * .7)))
        second_candidates = np.arange(first + 1, n_days - 1)
        second = int(second_candidates[np.argmin(abs(cumulative[second_candidates] - cumulative[-1] * .85))])
        self.boundaries = (daily.index[first], daily.index[second])
        masks = [daily.index <= self.boundaries[0],
                 (daily.index > self.boundaries[0]) & (daily.index <= self.boundaries[1]),
                 daily.index > self.boundaries[1]]
        summary = []
        for name, mask in zip(["train", "validation", "test"], masks):
            part = daily.loc[mask]
            summary.append(dict(dataset=name, date_start=str(part.index.min().date()),
                                date_end=str(part.index.max().date()), flight_count=int(part.flight_count.sum()),
                                delayed_pct=100 * part.delayed_count.sum() / part.flight_count.sum()))
        self.split_summary = pd.DataFrame(summary)
        training_count = summary[0]["flight_count"]
        sample_count = min(training_count, self.config["max_train_rows"])
        selected_ordinals = np.sort(np.random.default_rng(self.config["random_state"]).choice(
            training_count, sample_count, replace=False))
        pieces: dict[str, list[pd.DataFrame]] = {name: [] for name in ["train", "validation", "test"]}
        batches = [frame] if frame is not None else (
            batch.to_pandas(types_mapper=pd.ArrowDtype) for batch in self.dataset.scanner(
                columns=[*PREDICTION_FEATURES, *IDENTITY_COLUMNS, *CHECK_COLUMNS], batch_size=100_000).to_batches())
        offset = 0
        for batch in batches:
            batch = batch.loc[~batch.airport_identifier_unresolved].copy()
            batch["flight_date"] = pd.to_datetime(batch.flight_date)
            for name, mask in [("train", batch.flight_date.le(self.boundaries[0])),
                               ("validation", batch.flight_date.gt(self.boundaries[0]) & batch.flight_date.le(self.boundaries[1])),
                               ("test", batch.flight_date.gt(self.boundaries[1]))]:
                part = batch.loc[mask]
                if name == "train":
                    indexes = selected_ordinals[(selected_ordinals >= offset) & (selected_ordinals < offset + len(part))] - offset
                    offset += len(part)
                    part = part.iloc[indexes]
                if len(part):
                    pieces[name].append(part[[*PREDICTION_FEATURES, *IDENTITY_COLUMNS]])
        self.splits = {name: FlightSplit(pd.concat(parts, ignore_index=True).sort_values(
            ["flight_date", "flight_id"]).reset_index(drop=True)) for name, parts in pieces.items()}
        if offset != training_count:
            raise ValueError("Training scan count changed since date split")
        ids = [set(part.frame.flight_id) for part in self.splits.values()]
        if ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2]:
            raise ValueError("Flight identities overlap across splits")
        train, validation, test = [part.frame for part in self.splits.values()]
        assert train.flight_date.max() < validation.flight_date.min() < test.flight_date.min()
        assert validation.flight_date.max() < test.flight_date.min()
        if len(np.unique(self.splits["train"].y)) != 2 or len(np.unique(self.splits["validation"].y)) != 2:
            raise ValueError("Training and validation must contain both target classes")
        self.training_sample = dict(flight_count=len(train), random_state=self.config["random_state"],
                                   delayed_pct=100 * train.is_delayed.mean(),
                                   flight_ids_sha256=hashlib.sha256(train.flight_id.to_numpy(dtype=np.int64).tobytes()).hexdigest())
        return self.splits

    def build_preprocessor(self) -> ColumnTransformer:
        """Create unfitted numeric/categorical Pipelines with sparse one-hot output."""
        numeric = Pipeline([("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                            ("scaler", StandardScaler())])
        categorical = Pipeline([("imputer", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
                                ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=True,
                                                          dtype=np.float32))])
        return ColumnTransformer([("numeric", numeric, NUMERIC_FEATURES),
                                  ("categorical", categorical, CATEGORICAL_FEATURES)],
                                 sparse_threshold=1.0, remainder="drop")

    def build_models(self) -> dict[str, Pipeline]:
        """Give each candidate independent preprocessing and fixed training hyperparameters."""
        classifiers = {"Dummy": DummyClassifier(strategy="most_frequent")}
        for weight in [None, "balanced"]:
            suffix = "ordinary" if weight is None else "balanced"
            classifiers[f"Logistic Regression ({suffix})"] = LogisticRegression(
                solver="lbfgs", max_iter=300, tol=1e-4,
                class_weight=weight, random_state=self.config["random_state"])
            classifiers[f"Random Forest ({suffix})"] = RandomForestClassifier(
                n_estimators=self.config["n_estimators"], max_depth=self.config["max_depth"],
                min_samples_leaf=self.config["min_samples_leaf"], max_features="sqrt",
                n_jobs=self.config["n_jobs"], random_state=self.config["random_state"], class_weight=weight)
        preprocessor = self.build_preprocessor()
        self.models = {name: Pipeline([("preprocessor", clone(preprocessor)), ("classifier", classifier)])
                       for name, classifier in classifiers.items()}
        return self.models

    def predict(self, frame: pd.DataFrame, model_name: str | None = None) -> np.ndarray:
        """Predict class-1 probabilities in bounded batches; reject target or outcome inputs."""
        _require_columns(frame, PREDICTION_FEATURES, nonempty=True)
        if set(frame.columns) != set(PREDICTION_FEATURES):
            raise ValueError("Prediction requires exactly the safe feature allowlist")
        name = model_name or getattr(self, "best_model", None)
        if name not in self.models or name not in self.fit_seconds:
            raise ValueError("Train/select a model before prediction")
        results = []
        for start in range(0, len(frame), 50_000):
            x = prepare_features(frame.iloc[start:start + 50_000])
            model = self.models[name]
            positive_index = list(model.classes_).index(1)
            results.append(model.predict_proba(x)[:, positive_index])
        probabilities = np.concatenate(results)
        if not np.isfinite(probabilities).all() or not ((0 <= probabilities) & (probabilities <= 1)).all():
            raise ValueError("Classifier returned invalid probabilities")
        return probabilities

    def train(self) -> pd.DataFrame:
        """Fit the identical training IDs, compare weights and set thresholds on validation only."""
        if not self.splits:
            raise ValueError("Split data before training")
        if not self.models:
            self.build_models()
        train = self.splits["train"]
        x_train = prepare_features(train.frame[PREDICTION_FEATURES])
        rows = []
        for name, model in self.models.items():
            print(f"Training {name} on {len(x_train):,} flights", flush=True)
            started = perf_counter()
            model.fit(x_train, train.y)
            self.fit_seconds[name] = perf_counter() - started
            probabilities = self.predict(self.splits["validation"].frame[PREDICTION_FEATURES], name)
            threshold = .5 if name == "Dummy" else validation_threshold(self.splits["validation"].y, probabilities)
            self.thresholds[name] = threshold
            metrics = classification_metrics(self.splits["validation"].y, probabilities)
            tuned = classification_metrics(self.splits["validation"].y, probabilities, threshold)
            rows.append(dict(model=name, **metrics, validation_threshold=threshold,
                             tuned_f1=tuned["f1"], tuned_recall=tuned["recall"],
                             training_seconds=self.fit_seconds[name]))
            print(f"  fit={self.fit_seconds[name]:.1f}s; validation AP={metrics['average_precision']:.4f}", flush=True)
        self.validation_results = pd.DataFrame(rows)
        # Selection rule is fixed in advance: validation AP; F1 breaks ties. Test
        # labels/probabilities are not accessed anywhere in training or selection.
        for family in ["Logistic Regression", "Random Forest"]:
            candidates = self.validation_results.loc[self.validation_results.model.str.startswith(family)]
            self.selected[family] = candidates.sort_values(
                ["average_precision", "tuned_f1", "model"], ascending=[False, False, True]).iloc[0].model
        self.best_model = self.validation_results.loc[self.validation_results.model.isin(self.selected.values())].sort_values(
            ["average_precision", "tuned_f1", "model"], ascending=[False, False, True]).iloc[0].model
        return self.validation_results.copy()

    def evaluate(self) -> pd.DataFrame:
        """Evaluate frozen family winners and baseline once on the identical full test set."""
        if not self.selected:
            raise ValueError("Validation selection must precede test evaluation")
        test = self.splits["test"]
        rows, self.curves, self.confusions = [], {}, {}
        for name in ["Dummy", *self.selected.values()]:
            started = perf_counter()
            probabilities = self.predict(test.frame[PREDICTION_FEATURES], name)
            prediction_seconds = perf_counter() - started
            for threshold_type, threshold in [("standard", .5), ("validation F1", self.thresholds[name])]:
                if name == "Dummy" and threshold_type != "standard":
                    continue
                rows.append(dict(model=name, threshold_type=threshold_type, threshold=threshold,
                                 **classification_metrics(test.y, probabilities, threshold),
                                 training_seconds=self.fit_seconds[name], prediction_seconds=prediction_seconds,
                                 flight_count=len(test.frame)))
            self.confusions[name] = confusion_matrix(test.y, probabilities >= .5, labels=[0, 1])
            fpr, tpr, _ = roc_curve(test.y, probabilities)
            precision, recall, _ = precision_recall_curve(test.y, probabilities)
            # Thin displayed vertices only; all reported metrics use every test probability.
            roc_indices = np.unique(np.linspace(0, len(fpr) - 1, min(2000, len(fpr))).astype(int))
            pr_indices = np.unique(np.linspace(0, len(recall) - 1, min(2000, len(recall))).astype(int))
            self.curves[name] = dict(fpr=fpr[roc_indices], tpr=tpr[roc_indices],
                                     precision=precision[pr_indices], recall=recall[pr_indices])
        self.test_results = pd.DataFrame(rows)
        return self.test_results.copy()

    def compare_models(self) -> pd.DataFrame:
        """Return the conventional 0.5-threshold test comparison without reselection."""
        if not hasattr(self, "test_results"):
            raise ValueError("Evaluate the frozen models before comparison")
        return self.test_results.loc[self.test_results.threshold_type.eq("standard")].copy()

    def feature_effects(self) -> dict[str, pd.DataFrame]:
        """Map fitted coefficients/importances to transformed names; neither is causal."""
        if not self.selected:
            raise ValueError("Train models before interpreting features")
        effects = {}
        for family, name in self.selected.items():
            model = self.models[name]
            names = model.named_steps["preprocessor"].get_feature_names_out()
            classifier = model.named_steps["classifier"]
            values = classifier.coef_[0] if family == "Logistic Regression" else classifier.feature_importances_
            table = pd.DataFrame({"feature": names, "value": values})
            effects[family] = table.iloc[np.argsort(-abs(values))[:15]].reset_index(drop=True)
        return effects


def run_experiment(*, reuse_existing: bool = True, output_dir: Path | None = None,
                   **config: int) -> dict:
    """Train or reuse trusted local results with code/config/data/environment fingerprints.

    Joblib is only read from this project's generated local artifact, never from an
    external download. Delete stage6/experiment.joblib to force a new experiment.
    """
    import sklearn
    pipeline = ModelPipeline(**config)
    pipeline.processor.process(reuse_existing=True)
    output_dir = Path(output_dir or PROJECT_ROOT / "data/processed/stage6")
    output_dir.mkdir(parents=True, exist_ok=True)
    fingerprint = dict(config=pipeline.config, models_code=_file_hash(Path(__file__)),
                       data_manifest=_file_hash(pipeline.processor.output_dir / "manifest.json"),
                       sklearn=sklearn.__version__, pandas=pd.__version__, numpy=np.__version__)
    artifact = output_dir / "experiment.joblib"
    if reuse_existing and artifact.is_file():
        saved = joblib.load(artifact)
        if saved.get("fingerprint") == fingerprint:
            return saved
    pipeline.load_data()
    pipeline.split_data()
    pipeline.train()
    pipeline.evaluate()
    result = dict(fingerprint=fingerprint, split_summary=pipeline.split_summary,
                  training_sample=pipeline.training_sample, excluded_unresolved=pipeline.excluded_unresolved,
                  validation_results=pipeline.validation_results, test_results=pipeline.test_results,
                  best_model=pipeline.best_model, selected=pipeline.selected,
                  confusions=pipeline.confusions, curves=pipeline.curves,
                  feature_effects=pipeline.feature_effects(), test_prevalence=pipeline.splits["test"].y.mean(),
                  models={name: pipeline.models[name] for name in ["Dummy", *pipeline.selected.values()]})
    temporary = artifact.with_suffix(".tmp")
    joblib.dump(result, temporary, compress=3)
    temporary.replace(artifact)
    result["split_summary"].to_csv(output_dir / "splits.csv", index=False)
    result["test_results"].to_csv(output_dir / "metrics.csv", index=False)
    return result


def main() -> None:
    """Expose reproducible resource limits and print actual holdout metrics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-train-rows", type=int, default=500_000)
    parser.add_argument("--fresh", action="store_true", help="Retrain instead of reusing the local cache")
    args = parser.parse_args()
    results = run_experiment(reuse_existing=not args.fresh, max_train_rows=args.max_train_rows)
    print(results["split_summary"].to_string(index=False))
    print(results["test_results"].to_string(index=False))
    print("Selected on validation:", results["best_model"])


if __name__ == "__main__":
    main()
