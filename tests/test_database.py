"""
Tests for database models and repositories.
"""

from src.database.models import (
    Athlete,
    Injury,
    Prediction,
    Recommendation,
    TrainingSession
)


def test_athlete_model_creation():
    """
    Test Athlete model creation.
    """

    athlete = Athlete(
        athlete_name="John Doe",
        age=25,
        sport="Football",
        position="Forward"
    )

    assert athlete.athlete_name == "John Doe"
    assert athlete.age == 25
    assert athlete.sport == "Football"
    assert athlete.position == "Forward"


def test_injury_model_creation():
    """
    Test Injury model creation.
    """

    injury = Injury(
        athlete_id=1,
        injury_type="Hamstring",
        recovery_days=21,
        severity="Medium"
    )

    assert injury.athlete_id == 1
    assert injury.injury_type == "Hamstring"
    assert injury.recovery_days == 21
    assert injury.severity == "Medium"


def test_training_session_model_creation():
    """
    Test TrainingSession model creation.
    """

    session = TrainingSession(
        athlete_id=1,
        workload=120.0,
        recovery_score=80.0,
        fatigue_score=40.0,
        sleep_hours=8.0
    )

    assert session.athlete_id == 1
    assert session.workload == 120.0
    assert session.recovery_score == 80.0
    assert session.fatigue_score == 40.0
    assert session.sleep_hours == 8.0


def test_prediction_model_creation():
    """
    Test Prediction model creation.
    """

    prediction = Prediction(
        athlete_id=1,
        risk_score=0.82,
        high_risk=True,
        model_name="lightgbm"
    )

    assert prediction.athlete_id == 1
    assert prediction.risk_score == 0.82
    assert prediction.high_risk is True
    assert prediction.model_name == "lightgbm"


def test_recommendation_model_creation():
    """
    Test Recommendation model creation.
    """

    recommendation = Recommendation(
        athlete_id=1,
        recommendation_text=(
            "Reduce workload and improve recovery."
        )
    )

    assert recommendation.athlete_id == 1

    assert (
        recommendation.recommendation_text
        ==
        "Reduce workload and improve recovery."
    )


def test_athlete_default_relationships():
    """
    Test athlete relationship containers.
    """

    athlete = Athlete(
        athlete_name="Athlete",
        age=24,
        sport="Basketball"
    )

    assert hasattr(
        athlete,
        "injuries"
    )

    assert hasattr(
        athlete,
        "training_sessions"
    )

    assert hasattr(
        athlete,
        "predictions"
    )

    assert hasattr(
        athlete,
        "recommendations"
    )