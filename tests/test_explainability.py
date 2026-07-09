"""
Tests for explainability components.
"""

from unittest.mock import MagicMock

import pandas as pd

from src.explainability.feature_importance import (
    FeatureImportanceAnalyzer
)
from src.explainability.report_generator import (
    ExplainabilityReportGenerator
)


def test_feature_importance_extraction():
    """
    Test feature importance extraction.
    """

    model = MagicMock()

    model.feature_importance.return_value = {
        "fatigue_score": 0.42,
        "workload": 0.35,
        "recovery_score": 0.18
    }

    importance = (
        FeatureImportanceAnalyzer
        .extract_feature_importance(
            model=model,
            feature_names=[
                "fatigue_score",
                "workload",
                "recovery_score"
            ]
        )
    )

    assert len(importance) == 3

    assert (
        "fatigue_score"
        in importance
    )


def test_top_features():
    """
    Test top feature selection.
    """

    model = MagicMock()

    model.feature_importance.return_value = {
        "fatigue_score": 0.42,
        "workload": 0.35,
        "recovery_score": 0.18
    }

    result = (
        FeatureImportanceAnalyzer
        .top_features(
            model=model,
            feature_names=[
                "fatigue_score",
                "workload",
                "recovery_score"
            ],
            top_n=2
        )
    )

    assert len(result) == 2


def test_feature_importance_dataframe():
    """
    Test dataframe generation.
    """

    model = MagicMock()

    model.feature_importance.return_value = {
        "fatigue_score": 0.42,
        "workload": 0.35
    }

    dataframe = (
        FeatureImportanceAnalyzer
        .importance_dataframe(
            model=model,
            feature_names=[
                "fatigue_score",
                "workload"
            ]
        )
    )

    assert isinstance(
        dataframe,
        pd.DataFrame
    )

    assert (
        "feature"
        in dataframe.columns
    )

    assert (
        "importance"
        in dataframe.columns
    )


def test_generate_global_report():
    """
    Test global explainability report.
    """

    generator = (
        ExplainabilityReportGenerator()
    )

    report = (
        generator.generate_global_report(
            {
                "fatigue_score": 0.42,
                "workload": 0.35
            }
        )
    )

    assert (
        report["report_type"]
        == "global_explainability"
    )

    assert (
        report["feature_count"]
        == 2
    )


def test_generate_local_report():
    """
    Test local athlete report.
    """

    generator = (
        ExplainabilityReportGenerator()
    )

    report = (
        generator.generate_local_report(
            athlete_id=1,
            explanation={
                "fatigue_score": 0.50,
                "workload": 0.30,
                "recovery_score": -0.20
            }
        )
    )

    assert (
        report["athlete_id"]
        == 1
    )

    assert (
        report["report_type"]
        == "local_explainability"
    )


def test_generate_summary_report():
    """
    Test summary report.
    """

    generator = (
        ExplainabilityReportGenerator()
    )

    report = (
        generator.generate_summary_report(
            athlete_id=1,
            risk_score=0.82,
            feature_importance={
                "fatigue_score": 0.50,
                "workload": 0.30
            }
        )
    )

    assert (
        report["athlete_id"]
        == 1
    )

    assert (
        report["risk_score"]
        == 0.82
    )


def test_most_important_feature():
    """
    Test top feature identification.
    """

    model = MagicMock()

    model.feature_importance.return_value = {
        "fatigue_score": 0.50,
        "workload": 0.20
    }

    result = (
        FeatureImportanceAnalyzer
        .most_important_feature(
            model=model,
            feature_names=[
                "fatigue_score",
                "workload"
            ]
        )
    )

    assert (
        result["feature"]
        == "fatigue_score"
    )

    assert (
        result["importance"]
        == 0.50
    )