"""
Tests for feature engineering pipeline.
"""

import pandas as pd

from src.feature_engineering.feature_pipeline import (
    FeatureEngineeringPipeline
)


def test_pipeline_returns_dataframe():
    """
    Verify pipeline output type.
    """

    dataframe = pd.DataFrame(
        {
            "athlete_id": [1, 1],
            "session_date": pd.date_range("2024-01-01", periods=2),
            "workload": [100, 120],
            "fatigue_score": [50, 70],
            "recovery_score": [80, 75],
            "sleep_hours": [8, 7],
            "sleep_quality": [8, 7],
            "stress_score": [30, 40],
            "mood_score": [7, 6],
            "soreness_score": [3, 4]
        }
    )

    pipeline = (
        FeatureEngineeringPipeline()
    )

    transformed = pipeline.run(
        dataframe
    )

    assert isinstance(
        transformed,
        pd.DataFrame
    )


def test_row_count_preserved():
    """
    Verify row count remains unchanged.
    """

    dataframe = pd.DataFrame(
        {
            "athlete_id": [1, 1, 1],
            "session_date": pd.date_range("2024-01-01", periods=3),
            "workload": [100, 120, 140],
            "fatigue_score": [50, 70, 60],
            "recovery_score": [80, 75, 85],
            "sleep_hours": [8, 7, 9],
            "sleep_quality": [8, 7, 9],
            "stress_score": [30, 40, 25],
            "mood_score": [7, 6, 8],
            "soreness_score": [3, 4, 2]
        }
    )

    pipeline = (
        FeatureEngineeringPipeline()
    )

    transformed = pipeline.run(
        dataframe
    )

    assert (
        len(transformed)
        == len(dataframe)
    )


def test_no_empty_output():
    """
    Verify output dataframe
    is not empty.
    """

    dataframe = pd.DataFrame(
        {
            "athlete_id": [1],
            "session_date": pd.date_range("2024-01-01", periods=1),
            "workload": [100],
            "fatigue_score": [50],
            "recovery_score": [80],
            "sleep_hours": [8],
            "sleep_quality": [8],
            "stress_score": [30],
            "mood_score": [7],
            "soreness_score": [3]
        }
    )

    pipeline = (
        FeatureEngineeringPipeline()
    )

    transformed = pipeline.run(
        dataframe
    )

    assert not transformed.empty


def test_required_columns_exist():
    """
    Verify original columns survive
    transformation process.
    """

    dataframe = pd.DataFrame(
        {
            "athlete_id": [1],
            "session_date": pd.date_range("2024-01-01", periods=1),
            "workload": [100],
            "fatigue_score": [50],
            "recovery_score": [80],
            "sleep_hours": [8],
            "sleep_quality": [8],
            "stress_score": [30],
            "mood_score": [7],
            "soreness_score": [3]
        }
    )

    pipeline = (
        FeatureEngineeringPipeline()
    )

    transformed = pipeline.run(
        dataframe
    )

    assert "workload" in transformed.columns

    assert "fatigue_score" in transformed.columns

    assert "sleep_hours" in transformed.columns


def test_pipeline_handles_multiple_rows():
    """
    Verify pipeline handles
    batch processing.
    """

    dataframe = pd.DataFrame(
        {
            "athlete_id": [1, 1, 1, 1],
            "session_date": pd.date_range("2024-01-01", periods=4),
            "workload": [
                100,
                120,
                130,
                140
            ],
            "fatigue_score": [
                50,
                60,
                70,
                80
            ],
            "recovery_score": [
                80,
                75,
                70,
                80
            ],
            "sleep_hours": [
                8,
                7,
                6,
                8
            ],
            "sleep_quality": [
                8,
                7,
                6,
                8
            ],
            "stress_score": [
                30,
                40,
                50,
                30
            ],
            "mood_score": [
                7,
                6,
                5,
                7
            ],
            "soreness_score": [
                3,
                4,
                5,
                3
            ]
        }
    )

    pipeline = (
        FeatureEngineeringPipeline()
    )

    transformed = pipeline.run(
        dataframe
    )

    assert len(
        transformed
    ) == 4


def test_pipeline_handles_numeric_features():
    """
    Verify numeric columns remain numeric.
    """

    dataframe = pd.DataFrame(
        {
            "athlete_id": [1],
            "session_date": pd.date_range("2024-01-01", periods=1),
            "workload": [100],
            "fatigue_score": [50],
            "recovery_score": [80],
            "sleep_hours": [8],
            "sleep_quality": [8],
            "stress_score": [30],
            "mood_score": [7],
            "soreness_score": [3]
        }
    )

    pipeline = (
        FeatureEngineeringPipeline()
    )

    transformed = pipeline.run(
        dataframe
    )

    assert (
        transformed["workload"]
        .dtype
        != "object"
    )

    assert (
        transformed["fatigue_score"]
        .dtype
        != "object"
    )