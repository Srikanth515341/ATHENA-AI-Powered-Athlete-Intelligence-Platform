"""
Tests for ATHENA counterfactual analysis.
"""

import pandas as pd

from src.counterfactuals.scenario_generator import (
    ScenarioGenerator
)


def test_generate_scenarios():
    """
    Test counterfactual scenario generation.
    """

    current_data = pd.DataFrame(
        {
            "workload": [120],
            "sleep_hours": [6],
            "recovery_score": [60]
        }
    )

    counterfactual_data = pd.DataFrame(
        {
            "workload": [100],
            "sleep_hours": [8],
            "recovery_score": [80]
        }
    )

    scenarios = (
        ScenarioGenerator
        .generate_scenarios(
            current_data=current_data,
            counterfactual_data=counterfactual_data
        )
    )

    assert len(scenarios) == 1

    assert (
        len(
            scenarios[0][
                "required_changes"
            ]
        ) > 0
    )


def test_generate_recommendations():
    """
    Test recommendation generation
    from scenarios.
    """

    scenarios = [
        {
            "scenario_id": 1,
            "required_changes": [
                {
                    "feature":
                        "workload",
                    "current_value":
                        120,
                    "recommended_value":
                        100
                }
            ]
        }
    ]

    recommendations = (
        ScenarioGenerator
        .generate_recommendations(
            scenarios
        )
    )

    assert (
        len(recommendations)
        == 1
    )

    assert (
        "Change workload"
        in recommendations[0][
            "actions"
        ][0]
    )


def test_summary():
    """
    Test scenario summary.
    """

    scenarios = [
        {
            "scenario_id": 1,
            "required_changes": [
                {
                    "feature":
                        "workload"
                },
                {
                    "feature":
                        "sleep_hours"
                }
            ]
        }
    ]

    summary = (
        ScenarioGenerator.summary(
            scenarios
        )
    )

    assert (
        summary["scenario_count"]
        == 1
    )

    assert (
        summary[
            "total_recommended_changes"
        ]
        == 2
    )


def test_empty_scenarios_summary():
    """
    Test empty scenario list.
    """

    summary = (
        ScenarioGenerator.summary(
            []
        )
    )

    assert (
        summary["scenario_count"]
        == 0
    )

    assert (
        summary[
            "total_recommended_changes"
        ]
        == 0
    )


def test_no_changes_scenario():
    """
    Test identical records.
    """

    current_data = pd.DataFrame(
        {
            "workload": [100]
        }
    )

    counterfactual_data = pd.DataFrame(
        {
            "workload": [100]
        }
    )

    scenarios = (
        ScenarioGenerator
        .generate_scenarios(
            current_data,
            counterfactual_data
        )
    )

    assert (
        len(
            scenarios[0][
                "required_changes"
            ]
        )
        == 0
    )


def test_multiple_counterfactuals():
    """
    Test multiple scenarios.
    """

    current_data = pd.DataFrame(
        {
            "workload": [120]
        }
    )

    counterfactual_data = pd.DataFrame(
        {
            "workload": [
                110,
                100,
                90
            ]
        }
    )

    scenarios = (
        ScenarioGenerator
        .generate_scenarios(
            current_data,
            counterfactual_data
        )
    )

    assert (
        len(scenarios)
        == 3
    )


def test_action_count():
    """
    Test recommendation action count.
    """

    scenarios = [
        {
            "scenario_id": 1,
            "required_changes": [
                {
                    "feature":
                        "workload",
                    "current_value":
                        120,
                    "recommended_value":
                        100
                },
                {
                    "feature":
                        "sleep_hours",
                    "current_value":
                        6,
                    "recommended_value":
                        8
                }
            ]
        }
    ]

    recommendations = (
        ScenarioGenerator
        .generate_recommendations(
            scenarios
        )
    )

    assert (
        len(
            recommendations[0][
                "actions"
            ]
        )
        == 2
    )