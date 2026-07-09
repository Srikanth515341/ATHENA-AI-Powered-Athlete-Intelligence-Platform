"""
Tests for ATHENA metrics utility.
"""

from src.utils.metrics import (
    MetricsEvaluator
)


def test_accuracy():
    """
    Test accuracy calculation.
    """

    y_true = [1, 0, 1, 1]
    y_pred = [1, 0, 1, 0]

    result = MetricsEvaluator.accuracy(
        y_true,
        y_pred
    )

    assert result == 0.75


def test_precision():
    """
    Test precision calculation.
    """

    y_true = [1, 0, 1, 1]
    y_pred = [1, 0, 1, 0]

    result = MetricsEvaluator.precision(
        y_true,
        y_pred
    )

    assert result == 1.0


def test_recall():
    """
    Test recall calculation.
    """

    y_true = [1, 0, 1, 1]
    y_pred = [1, 0, 1, 0]

    result = MetricsEvaluator.recall(
        y_true,
        y_pred
    )

    assert round(
        result,
        2
    ) == 0.67


def test_f1_score():
    """
    Test F1 calculation.
    """

    y_true = [1, 0, 1, 1]
    y_pred = [1, 0, 1, 0]

    result = MetricsEvaluator.f1(
        y_true,
        y_pred
    )

    assert round(
        result,
        2
    ) == 0.80


def test_roc_auc():
    """
    Test ROC AUC calculation.
    """

    y_true = [0, 1, 0, 1]

    y_proba = [
        0.10,
        0.90,
        0.20,
        0.80
    ]

    result = MetricsEvaluator.roc_auc(
        y_true,
        y_proba
    )

    assert result == 1.0


def test_confusion_matrix():
    """
    Test confusion matrix.
    """

    y_true = [1, 0, 1, 1]

    y_pred = [1, 0, 1, 0]

    result = MetricsEvaluator.confusion(
        y_true,
        y_pred
    )

    assert result == [
        [1, 0],
        [1, 2]
    ]


def test_complete_evaluation():
    """
    Test evaluation report.
    """

    y_true = [1, 0, 1, 1]

    y_pred = [1, 0, 1, 0]

    y_proba = [
        0.90,
        0.20,
        0.80,
        0.30
    ]

    report = MetricsEvaluator.evaluate(
        y_true=y_true,
        y_pred=y_pred,
        y_proba=y_proba
    )

    assert "metrics" in report

    assert "confusion_matrix" in report

    assert (
        report["metrics"]["accuracy"]
        == 0.75
    )