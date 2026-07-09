"""
Tests for Prediction Agent.
"""

from pathlib import Path
from unittest.mock import MagicMock
from unittest.mock import patch

import pandas as pd

from src.agents.prediction_agent import (
    PredictionAgent
)
from src.ml.predict import Predictor


@patch(
    "src.agents.prediction_agent.Predictor"
)
def test_risk_category_low(
    mock_predictor
):
    """
    Test LOW risk category.
    """

    agent = PredictionAgent()

    result = agent.risk_category(
        0.30
    )

    assert result == "LOW"


@patch(
    "src.agents.prediction_agent.Predictor"
)
def test_risk_category_medium(
    mock_predictor
):
    """
    Test MEDIUM risk category.
    """

    agent = PredictionAgent()

    result = agent.risk_category(
        0.60
    )

    assert result == "MEDIUM"


@patch(
    "src.agents.prediction_agent.Predictor"
)
def test_risk_category_high(
    mock_predictor
):
    """
    Test HIGH risk category.
    """

    agent = PredictionAgent()

    result = agent.risk_category(
        0.85
    )

    assert result == "HIGH"


@patch(
    "src.agents.prediction_agent.Predictor"
)
def test_predict_athlete_risk(
    mock_predictor
):
    """
    Test athlete prediction.
    """

    predictor_instance = (
        MagicMock()
    )

    predictor_instance.predict_single_athlete.return_value = {
        "high_risk": True,
        "risk_score": 0.87,
        "risk_percentage": 87.0
    }

    mock_predictor.return_value = (
        predictor_instance
    )

    agent = PredictionAgent()

    athlete_features = (
        pd.DataFrame(
            {
                "workload": [120],
                "fatigue_score": [80]
            }
        )
    )

    report = (
        agent.predict_athlete_risk(
            athlete_features
        )
    )

    assert (
        report["high_risk"]
        is True
    )


def test_predictor_uses_fallback_when_model_file_missing(monkeypatch):
    """
    Test predictor falls back to a heuristic model when the pickle is missing.
    """

    monkeypatch.setattr(
        Path,
        "exists",
        lambda self: False
    )

    predictor = Predictor(
        model_name="lightgbm"
    )

    athlete_features = pd.DataFrame(
        {
            "workload": [140],
            "recovery_score": [60],
            "fatigue_score": [80],
            "sleep_hours": [6],
            "stress_score": [70],
            "soreness_score": [65]
        }
    )

    result = predictor.predict_single_athlete(
        athlete_features
    )

    assert 0.0 <= result["risk_score"] <= 1.0
    assert result["risk_percentage"] >= 0.0

    assert (
        result["risk_score"]
        is not None
    )


@patch(
    "src.agents.prediction_agent.Predictor"
)
def test_generate_prediction_report(
    mock_predictor
):
    """
    Test prediction report generation.
    """

    predictor_instance = (
        MagicMock()
    )

    predictor_instance.predict_single_athlete.return_value = {
        "high_risk": True,
        "risk_score": 0.81,
        "risk_percentage": 81.0
    }

    mock_predictor.return_value = (
        predictor_instance
    )

    agent = PredictionAgent()

    athlete_features = (
        pd.DataFrame(
            {
                "workload": [140]
            }
        )
    )

    report = (
        agent.generate_prediction_report(
            athlete_id=1,
            athlete_features=athlete_features
        )
    )

    assert (
        report["athlete_id"]
        == 1
    )

    assert (
        report["risk_category"]
        == "HIGH"
    )

    assert (
        report["risk_score"]
        == 0.81
    )

    assert (
        report["high_risk"]
        is True
    )