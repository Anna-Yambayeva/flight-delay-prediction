"""Validate reusable ML report charts with small explicit metric inputs."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from src.visualization import (plot_classification_curves, plot_confusion_matrices,
                               plot_feature_effects, plot_model_metrics)


def test_ml_charts(tmp_path):
    """Produce labeled, saved figures for confusion, ranking, metrics and feature effects."""
    metrics = pd.DataFrame([dict(model='LR', accuracy=.8, precision=.5, recall=.4,
                                f1=.44, roc_auc=.7, average_precision=.4)])
    curves = {'LR': dict(fpr=np.array([0, 1]), tpr=np.array([0, 1]),
                         recall=np.array([0, 1]), precision=np.array([1, .2]))}
    effects = {name: pd.DataFrame(dict(feature=['numeric__distance'], value=[value]))
               for name, value in [('Logistic Regression', -.2), ('Random Forest', .3)]}
    charts = [plot_confusion_matrices({'LR': np.array([[8, 2], [3, 4]])}),
              plot_classification_curves(curves, metrics, .2),
              plot_model_metrics(metrics, output_path=tmp_path/'metrics.png'),
              plot_feature_effects(effects)]
    for fig in charts:
        assert fig.axes and all(ax.get_xlabel() and ax.get_ylabel() for ax in fig.axes)
        fig.canvas.draw()
        plt.close(fig)
    assert (tmp_path/'metrics.png').is_file()


@pytest.mark.parametrize('matrix', [np.zeros((2, 2)), np.ones((3, 3)), np.array([[1, -1], [2, 3]]), np.array([[1, np.nan], [2, 3]])])
def test_bad_confusion(matrix):
    """Reject invalid counts instead of displaying a misleading confusion heatmap."""
    with pytest.raises(ValueError): plot_confusion_matrices({'LR': matrix})


def test_empty_model_chart_inputs():
    """Reject absent model/chart data with explicit errors."""
    for operation in [lambda: plot_confusion_matrices({}),
                      lambda: plot_model_metrics(pd.DataFrame()),
                      lambda: plot_feature_effects({}),
                      lambda: plot_classification_curves({}, pd.DataFrame(), .2)]:
        with pytest.raises(ValueError): operation()
