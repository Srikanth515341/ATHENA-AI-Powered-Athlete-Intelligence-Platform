"""
Tests for ATHENA dashboard pages.
"""

from unittest.mock import MagicMock
from unittest.mock import patch

from src.dashboard.home import render as home_render


@patch(
    "src.dashboard.home.st"
)
def test_home_page_render(
    mock_streamlit
):
    """
    Test home page rendering.
    """
    
    # Mock st.columns to return 4 columns
    mock_streamlit.columns.return_value = [
        MagicMock(),
        MagicMock(),
        MagicMock(),
        MagicMock()
    ]

    home_render()

    assert (
        mock_streamlit.title.called
    )

    assert (
        mock_streamlit.markdown.called
    )


@patch(
    "src.dashboard.prediction_dashboard.st"
)
@patch(
    "src.dashboard.prediction_dashboard.PredictionAgent"
)
def test_prediction_dashboard(
    mock_agent,
    mock_streamlit
):
    """
    Test prediction dashboard.
    """

    mock_streamlit.button.return_value = True

    agent_instance = MagicMock()

    agent_instance.generate_prediction_report.return_value = {
        "risk_score": 0.82,
        "risk_percentage": 82.0,
        "risk_category": "HIGH"
    }

    mock_agent.return_value = (
        agent_instance
    )

    from src.dashboard.prediction_dashboard import (
        PredictionDashboard
    )

    dashboard = (
        PredictionDashboard()
    )

    dashboard.render()

    assert (
        mock_streamlit.title.called
    )


@patch(
    "src.dashboard.recommendation_dashboard.st"
)
@patch(
    "src.dashboard.recommendation_dashboard.RecommendationAgent"
)
def test_recommendation_dashboard(
    mock_agent,
    mock_streamlit
):
    """
    Test recommendation dashboard.
    """

    mock_streamlit.button.return_value = True
    mock_streamlit.number_input.return_value = 1
    mock_streamlit.slider.return_value = 0.75
    mock_streamlit.text_input.return_value = "test_factor"

    agent_instance = MagicMock()

    agent_instance.create_report.return_value = {
        "athlete_id": 1,
        "risk_score": 0.75,
        "recommendations": [
            "Reduce workload"
        ]
    }

    mock_agent.return_value = (
        agent_instance
    )

    from src.dashboard.recommendation_dashboard import (
        RecommendationDashboard
    )

    dashboard = (
        RecommendationDashboard()
    )

    dashboard.render()

    assert (
        mock_streamlit.title.called
    )
