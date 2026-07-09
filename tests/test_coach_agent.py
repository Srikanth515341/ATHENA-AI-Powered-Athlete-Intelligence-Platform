"""
Tests for Coach Agent.
"""

from unittest.mock import MagicMock
from unittest.mock import patch

import pandas as pd

from src.agents.coach_agent import (
    CoachAgent
)


@patch(
    "src.agents.coach_agent.DataAgent"
)
@patch(
    "src.agents.coach_agent.PredictionAgent"
)
@patch(
    "src.agents.coach_agent.RecommendationAgent"
)
def test_generate_coach_summary(
    mock_recommendation,
    mock_prediction,
    mock_data
):
    """
    Test coach summary generation.
    """

    data_instance = MagicMock()

    data_instance.get_athlete_profile.return_value = {
        "athlete_id": 1,
        "athlete_name": "John Doe",
        "sport": "Football"
    }

    prediction_instance = (
        MagicMock()
    )

    prediction_instance.generate_prediction_report.return_value = {
        "risk_score": 0.85,
        "risk_category": "HIGH"
    }

    recommendation_instance = (
        MagicMock()
    )

    recommendation_instance.create_report.return_value = {
        "recommendations": [
            "Reduce workload"
        ]
    }

    mock_data.return_value = (
        data_instance
    )

    mock_prediction.return_value = (
        prediction_instance
    )

    mock_recommendation.return_value = (
        recommendation_instance
    )

    agent = CoachAgent()

    summary = (
        agent.generate_coach_summary(
            athlete_id=1,
            athlete_features=pd.DataFrame(
                {
                    "workload": [120]
                }
            ),
            top_risk_factors={
                "workload": 0.5
            }
        )
    )

    assert (
        summary["athlete"][
            "athlete_name"
        ]
        == "John Doe"
    )

    assert (
        summary["prediction"][
            "risk_score"
        ]
        == 0.85
    )


def test_athlete_status_low():
    """
    Test LOW status.
    """

    agent = CoachAgent()

    result = (
        agent.athlete_status(
            0.25
        )
    )

    assert result == "Low Risk"


def test_athlete_status_moderate():
    """
    Test MODERATE status.
    """

    agent = CoachAgent()

    result = (
        agent.athlete_status(
            0.60
        )
    )

    assert result == "Moderate Risk"


def test_athlete_status_high():
    """
    Test HIGH status.
    """

    agent = CoachAgent()

    result = (
        agent.athlete_status(
            0.90
        )
    )

    assert result == "High Risk"


def test_generate_coach_message():
    """
    Test coach message generation.
    """

    agent = CoachAgent()

    message = (
        agent.generate_coach_message(
            athlete_name="John Doe",
            risk_score=0.80
        )
    )

    assert (
        "John Doe"
        in message
    )

    assert (
        "High Risk"
        in message
    )


@patch(
    "src.agents.coach_agent.DataAgent"
)
@patch(
    "src.agents.coach_agent.PredictionAgent"
)
@patch(
    "src.agents.coach_agent.RecommendationAgent"
)
def test_generate_complete_report(
    mock_recommendation,
    mock_prediction,
    mock_data
):
    """
    Test complete coach report.
    """

    data_instance = MagicMock()

    data_instance.get_athlete_profile.return_value = {
        "athlete_name": "John Doe"
    }

    prediction_instance = (
        MagicMock()
    )

    prediction_instance.generate_prediction_report.return_value = {
        "risk_score": 0.85
    }

    recommendation_instance = (
        MagicMock()
    )

    recommendation_instance.create_report.return_value = {
        "recommendations": [
            "Reduce workload"
        ]
    }

    mock_data.return_value = (
        data_instance
    )

    mock_prediction.return_value = (
        prediction_instance
    )

    mock_recommendation.return_value = (
        recommendation_instance
    )

    agent = CoachAgent()

    report = (
        agent.generate_complete_report(
            athlete_id=1,
            athlete_features=pd.DataFrame(
                {
                    "workload": [120]
                }
            ),
            top_risk_factors={
                "workload": 0.5
            }
        )
    )

    assert (
        "coach_message"
        in report
    )

    assert (
        report["athlete"][
            "athlete_name"
        ]
        == "John Doe"
    )


@patch(
    "src.agents.coach_agent.RecommendationAgent"
)
def test_save_recommendations(
    mock_recommendation
):
    """
    Test recommendation persistence.
    """

    recommendation_instance = (
        MagicMock()
    )

    mock_recommendation.return_value = (
        recommendation_instance
    )

    agent = CoachAgent()

    agent.save_recommendations(
        athlete_id=1,
        risk_score=0.75,
        top_risk_factors={
            "fatigue_score": 0.4
        }
    )

    recommendation_instance.generate_and_save.assert_called_once()