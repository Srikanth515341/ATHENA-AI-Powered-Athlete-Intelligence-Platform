"""
Tests for ATHENA pipelines.
"""

from unittest.mock import MagicMock
from unittest.mock import patch

import pandas as pd

from src.pipelines.training_pipeline import (
    TrainingPipeline
)
from src.pipelines.prediction_pipeline import (
    PredictionPipeline
)
from src.pipelines.recommendation_pipeline import (
    RecommendationPipeline
)


@patch(
    "src.pipelines.training_pipeline.FeatureEngineeringPipeline"
)
@patch(
    "src.pipelines.training_pipeline.PreprocessingPipeline"
)
def test_training_prepare_dataset(
    mock_preprocessing,
    mock_feature
):
    """
    Test dataset preparation.
    """

    feature_instance = MagicMock()

    feature_instance.run.return_value = (
        pd.DataFrame(
            {
                "workload": [100],
                "injury": [1]
            }
        )
    )

    mock_feature.return_value = (
        feature_instance
    )

    preprocess_instance = (
        MagicMock()
    )

    preprocess_instance.process.return_value = (
        pd.DataFrame(
            {
                "workload": [100]
            }
        ),
        MagicMock()
    )

    mock_preprocessing.return_value = (
        preprocess_instance
    )

    pipeline = TrainingPipeline()

    x, y, scaler = (
        pipeline.prepare_dataset(
            dataframe=pd.DataFrame(),
            target_column="injury"
        )
    )

    assert len(x) == 1

    assert len(y) == 1

    assert scaler is not None


@patch(
    "src.pipelines.prediction_pipeline.PredictionAgent"
)
def test_prediction_pipeline_report(
    mock_agent
):
    """
    Test prediction report generation.
    """

    agent_instance = MagicMock()

    agent_instance.predict_and_save.return_value = {
        "risk_score": 0.80,
        "risk_category": "HIGH"
    }

    mock_agent.return_value = (
        agent_instance
    )

    pipeline = PredictionPipeline()

    pipeline.prediction_agent = (
        agent_instance
    )

    report = (
        pipeline.predict_athlete(
            athlete_id=1,
            athlete_features=
            pd.DataFrame(
                {
                    "athlete_id": [1],
                    "session_date": [pd.Timestamp("2024-01-01")],
                    "workload": [120],
                    "fatigue_score": [60],
                    "recovery_score": [75],
                    "sleep_hours": [7],
                    "sleep_quality": [7],
                    "stress_score": [35],
                    "mood_score": [7],
                    "soreness_score": [3]
                }
            )
        )
    )

    assert (
        report["risk_score"]
        == 0.80
    )


@patch(
    "src.pipelines.recommendation_pipeline.RecommendationAgent"
)
def test_recommendation_pipeline(
    mock_agent
):
    """
    Test recommendation generation.
    """

    recommendation_instance = (
        MagicMock()
    )

    recommendation_instance.create_report.return_value = {
        "recommendations": [
            "Reduce workload"
        ]
    }

    recommendation_instance.generate_and_save.return_value = {
        "recommendations": [
            "Reduce workload"
        ]
    }

    mock_agent.return_value = (
        recommendation_instance
    )

    pipeline = (
        RecommendationPipeline()
    )

    pipeline.recommendation_agent = (
        recommendation_instance
    )

    pipeline.prediction_agent = (
        MagicMock()
    )

    pipeline.prediction_agent.generate_prediction_report.return_value = {
        "risk_score": 0.90
    }

    report = pipeline.run(
        athlete_id=1,
        athlete_features=pd.DataFrame(
            {
                "workload": [150]
            }
        ),
        top_risk_factors={
            "workload": 0.5
        }
    )

    assert (
        report["prediction"]
        ["risk_score"]
        == 0.90
    )


def test_pipeline_input_dataframe():
    """
    Verify dataframe creation.
    """

    dataframe = pd.DataFrame(
        {
            "workload": [100],
            "fatigue_score": [50]
        }
    )

    assert not dataframe.empty

    assert len(
        dataframe.columns
    ) == 2


def test_pipeline_top_risk_factors():
    """
    Verify risk factor dictionary.
    """

    factors = {
        "workload": 0.4,
        "fatigue_score": 0.3
    }

    assert (
        "workload"
        in factors
    )

    assert (
        factors["workload"]
        == 0.4
    )