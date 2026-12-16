"""Fast, independent chronological ML tests using tiny in-memory flight fixtures."""

import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.metrics import average_precision_score, roc_auc_score

from src.models import (ModelPipeline, NUMERIC_FEATURES, classification_metrics,
                        prepare_features, validation_threshold)
from src.processing import PREDICTION_FEATURES


@pytest.fixture
def flights():
    """Provide 120 eligible flights across 30 days, with two classes on every date."""
    n = 120
    date = pd.Series(pd.date_range("2015-01-01", periods=30).repeat(4))
    frame = pd.DataFrame(dict(flight_id=np.arange(1, n + 1), flight_date=date,
        scheduled_hour=np.tile([7, 12, 18, 22], 30), day_of_week=date.dt.day_of_week,
        month=date.dt.month, is_weekend=date.dt.day_of_week.ge(5), season="winter",
        time_of_day=np.tile(["morning", "afternoon", "evening", "night"], 30),
        distance=700., distance_missing=False, distance_category="medium",
        airline_code="AA", origin_airport="ATL", destination_airport="JFK", route="ATL -> JFK",
        airport_identifier_unresolved=False, arrival_delay=np.tile([-5., 15., 16., 35.], 30),
        cancelled=0, diverted=0))
    frame["is_delayed"] = frame.arrival_delay.gt(15).astype("Int8")
    return frame


@pytest.fixture
def fitted(flights):
    """Fit all candidates on a tiny fixture with inexpensive tree parameters."""
    pipeline = ModelPipeline(max_train_rows=50, n_estimators=3, max_depth=3, min_samples_leaf=2, n_jobs=1)
    pipeline.split_data(flights)
    pipeline.train()
    return pipeline


def test_chronology_and_disjoint_ids(flights):
    """Keep whole dates and identities disjoint, independent of input row ordering."""
    pipeline = ModelPipeline()
    splits = pipeline.split_data(flights.sample(frac=1, random_state=9))
    a, b, c = [part.frame for part in splits.values()]
    assert a.flight_date.max() < b.flight_date.min()
    assert b.flight_date.max() < c.flight_date.min()
    assert not (set(a.flight_id) & set(b.flight_id) | set(b.flight_id) & set(c.flight_id) | set(a.flight_id) & set(c.flight_id))
    assert len(a) + len(b) + len(c) == len(flights)
    assert set(a.flight_date).isdisjoint(b.flight_date)
    assert all(len(x.frame) % 4 == 0 for x in splits.values())


def test_training_sample_reproducibility(flights):
    """Sample only the earlier training population and keep both holdouts complete."""
    a, b = ModelPipeline(max_train_rows=20), ModelPipeline(max_train_rows=20)
    a.split_data(flights)
    b.split_data(flights)
    assert a.training_sample == b.training_sample
    assert len(a.splits['train'].frame) == 20
    assert len(a.splits['test'].frame) == int(a.split_summary.iloc[2].flight_count)
    assert len(a.splits['validation'].frame) == int(a.split_summary.iloc[1].flight_count)


@pytest.mark.parametrize('leak', ['arrival_delay', 'is_delayed', 'departure_delay', 'WEATHER_DELAY', 'temperature_f', 'delay_rate_pct'])
def test_forbidden_inputs(flights, leak):
    """Reject all extra inputs rather than silently dropping potentially leaking fields."""
    x = flights[PREDICTION_FEATURES].assign(**{leak: 0})
    with pytest.raises(ValueError, match='extra/leaking'):
        prepare_features(x)


def test_preprocessor_nullable_missing_and_unknown(flights):
    """Fit sparse numeric/categorical transforms on training values, tolerating new categories."""
    frame = flights[PREDICTION_FEATURES].copy()
    frame['distance'] = pd.Series([pd.NA] + [700.] * 119, dtype='Float64')
    frame['airline_code'] = pd.Series([pd.NA] + ['AA'] * 119, dtype='string[pyarrow]')
    processor = ModelPipeline().build_preprocessor()
    assert isinstance(processor, ColumnTransformer)
    encoded = processor.fit_transform(prepare_features(frame))
    assert sparse.issparse(encoded)
    future = frame.iloc[:3].copy()
    future['airline_code'] = 'UNSEEN'
    future['distance'] = pd.NA
    result = processor.transform(prepare_features(future))
    assert np.isfinite(result.data).all()
    assert result.shape[1] == encoded.shape[1]
    assert processor.named_transformers_['numeric'].named_steps['imputer'].statistics_[NUMERIC_FEATURES.index('distance')] == 700
    assert not any('UNSEEN' in name for name in processor.get_feature_names_out())


def test_training_fits_independent_preprocessors(fitted):
    """Give each estimator its own fitted transformer and never fit holdout categories."""
    preprocessors = [model.named_steps['preprocessor'] for model in fitted.models.values()]
    assert len({id(p) for p in preprocessors}) == 5
    assert len(fitted.validation_results) == 5
    assert fitted.best_model in fitted.selected.values()
    for processor in preprocessors:
        assert list(processor.feature_names_in_) == PREDICTION_FEATURES


def test_probabilities_evaluation_and_feature_mapping(fitted):
    """Measure the same test population, return proper probabilities and mapped feature names."""
    test = fitted.splits['test'].frame
    probabilities = fitted.predict(test[PREDICTION_FEATURES])
    assert probabilities.shape == (len(test),)
    assert ((0 <= probabilities) & (probabilities <= 1)).all()
    table = fitted.evaluate()
    assert len(fitted.compare_models()) == 3
    assert table.flight_count.eq(len(test)).all()
    assert set(fitted.feature_effects()) == {'Logistic Regression', 'Random Forest'}
    assert all(c.shape == (2, 2) and c.sum() == len(test) for c in fitted.confusions.values())


def test_holdout_not_used_in_fit(flights):
    """Keep a holdout-only airport/category outside every fitted encoder vocabulary."""
    flights.loc[flights.flight_date.ge('2015-01-23'), 'airline_code'] = 'HOLDOUT'
    pipeline = ModelPipeline(n_estimators=2, min_samples_leaf=2, n_jobs=1)
    pipeline.split_data(flights)
    pipeline.train()
    for model in pipeline.models.values():
        assert not any('HOLDOUT' in name for name in model.named_steps['preprocessor'].get_feature_names_out())


def test_probability_metrics_and_zero_predictions():
    """Use probabilities for ranking metrics and explicit zero precision/recall behavior."""
    y, p = np.array([0, 1, 0, 1]), np.array([.1, .4, .2, .3])
    metrics = classification_metrics(y, p)
    assert metrics['accuracy'] == .5
    assert metrics['precision'] == metrics['recall'] == metrics['f1'] == 0
    assert metrics['roc_auc'] == roc_auc_score(y, p) == 1
    assert metrics['average_precision'] == average_precision_score(y, p) == 1
    assert validation_threshold(y, p) == .3


@pytest.mark.parametrize('y,p', [([], []), ([0, 2], [.2, .3]), ([0, 1], [.2]), ([0, 1], [.2, np.nan]), ([0, 1], [.2, 1.1])])
def test_invalid_metrics(y, p):
    """Fail clearly on empty, nonbinary, mismatched or invalid probability vectors."""
    with pytest.raises(ValueError):
        classification_metrics(np.array(y), np.array(p))


@pytest.mark.parametrize('mutation', ['empty', 'duplicate', 'target', 'cancelled', 'diverted', 'unresolved', 'missing', 'dates', 'fractional_id', 'time_of_day', 'infinite'])
def test_invalid_cohorts(flights, mutation):
    """Reject unusable supervision, repeated identities and insufficient chronology."""
    if mutation == 'empty': flights = flights.iloc[:0]
    elif mutation == 'duplicate': flights.loc[1, 'flight_id'] = 1
    elif mutation == 'target': flights.loc[0, 'is_delayed'] = 1
    elif mutation == 'cancelled': flights.loc[0, 'cancelled'] = 1
    elif mutation == 'diverted': flights.loc[0, 'diverted'] = 1
    elif mutation == 'unresolved': flights.loc[0, 'airport_identifier_unresolved'] = True
    elif mutation == 'missing': flights.loc[0, 'arrival_delay'] = np.nan
    elif mutation == 'dates': flights['flight_date'] = pd.Timestamp('2015-01-01')
    elif mutation == 'fractional_id': flights['flight_id'] = flights.flight_id.astype(float) + .5
    elif mutation == 'time_of_day': flights['flight_date'] += pd.Timedelta(hours=1)
    elif mutation == 'infinite': flights.loc[0, 'arrival_delay'] = np.inf
    with pytest.raises(ValueError):
        ModelPipeline().split_data(flights)


def test_state_guards_and_empty_features(flights):
    """Report misuse of model lifecycle and empty prediction requests explicitly."""
    pipeline = ModelPipeline()
    for operation in [pipeline.train, pipeline.evaluate, pipeline.compare_models, pipeline.feature_effects]:
        with pytest.raises(ValueError): operation()
    with pytest.raises(ValueError): pipeline.predict(flights[PREDICTION_FEATURES])
    with pytest.raises(ValueError): prepare_features(flights[PREDICTION_FEATURES].iloc[:0])


@pytest.mark.parametrize('config', [{'max_train_rows': 0}, {'n_estimators': True}, {'n_jobs': -1}, {'random_state': -1}])
def test_invalid_configuration(config):
    """Reject invalid resource limits and random seeds before any I/O."""
    with pytest.raises(ValueError): ModelPipeline(**config)
