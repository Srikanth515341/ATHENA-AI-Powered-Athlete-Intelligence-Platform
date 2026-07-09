"""
Tests for Recommendation Agent.
"""

from src.agents.recommendation_agent import (
    RecommendationAgent
)


def test_generate_recommendations_high_risk():
    """
    Test recommendations for
    high-risk athletes.
    """

    recommendations = (
        RecommendationAgent
        .generate_recommendations(
            risk_score=0.85,
            top_risk_factors={
                "fatigue_score": 0.50,
                "workload": 0.40
            }
        )
    )

    assert len(
        recommendations
    ) > 0

    assert any(
        "Reduce training workload"
        in recommendation
        for recommendation
        in recommendations
    )


def test_generate_recommendations_medium_risk():
    """
    Test recommendations for
    medium-risk athletes.
    """

    recommendations = (
        RecommendationAgent
        .generate_recommendations(
            risk_score=0.60,
            top_risk_factors={
                "fatigue_score": 0.50
            }
        )
    )

    assert any(
        "Monitor workload progression"
        in recommendation
        for recommendation
        in recommendations
    )


def test_generate_recommendations_low_risk():
    """
    Test recommendations for
    low-risk athletes.
    """

    recommendations = (
        RecommendationAgent
        .generate_recommendations(
            risk_score=0.20,
            top_risk_factors={
                "sleep_hours": 0.10
            }
        )
    )

    assert any(
        "Maintain current training plan"
        in recommendation
        for recommendation
        in recommendations
    )


def test_create_report():
    """
    Test recommendation report generation.
    """

    agent = RecommendationAgent()

    report = agent.create_report(
        athlete_id=1,
        risk_score=0.80,
        top_risk_factors={
            "fatigue_score": 0.45,
            "workload": 0.35
        }
    )

    assert report["athlete_id"] == 1

    assert report["risk_score"] == 0.80

    assert (
        "recommendations"
        in report
    )

    assert isinstance(
        report["recommendations"],
        list
    )


def test_top_risk_factor_present():
    """
    Verify risk factor recommendations
    are generated.
    """

    recommendations = (
        RecommendationAgent
        .generate_recommendations(
            risk_score=0.85,
            top_risk_factors={
                "fatigue_score": 0.5
            }
        )
    )

    assert any(
        "Fatigue Score"
        in recommendation
        for recommendation
        in recommendations
    )