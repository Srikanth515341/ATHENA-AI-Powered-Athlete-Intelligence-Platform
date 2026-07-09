"""
Tests for data validation module.
"""

import pandas as pd
import pytest

from src.data_validation.data_validator import (
    DataValidator
)


def test_missing_values_detection():
    """
    Test missing value detection.
    """

    dataframe = pd.DataFrame(
        {
            "workload": [100, None],
            "fatigue_score": [50, 60]
        }
    )

    validator = DataValidator()

    result = validator.check_missing_values(
        dataframe
    )

    assert result is False


def test_valid_dataframe():
    """
    Test valid dataframe.
    """

    dataframe = pd.DataFrame(
        {
            "workload": [100, 120],
            "fatigue_score": [50, 60]
        }
    )

    validator = DataValidator()

    result = validator.check_missing_values(
        dataframe
    )

    assert result is True


def test_duplicate_detection():
    """
    Test duplicate row detection.
    """

    dataframe = pd.DataFrame(
        {
            "workload": [100, 100],
            "fatigue_score": [50, 50]
        }
    )

    validator = DataValidator()

    duplicate_count = (
        validator.check_duplicates(
            dataframe
        )
    )

    assert duplicate_count == 1


def test_column_validation():
    """
    Test required column validation.
    """

    dataframe = pd.DataFrame(
        {
            "workload": [100],
            "fatigue_score": [50]
        }
    )

    validator = DataValidator()

    required_columns = [
        "workload",
        "fatigue_score"
    ]

    assert validator.validate_columns(
        dataframe,
        required_columns
    )


def test_missing_column_validation():
    """
    Test missing column detection.
    """

    dataframe = pd.DataFrame(
        {
            "workload": [100]
        }
    )

    validator = DataValidator()

    required_columns = [
        "workload",
        "fatigue_score"
    ]

    assert (
        validator.validate_columns(
            dataframe,
            required_columns
        )
        is False
    )


def test_numeric_validation():
    """
    Test numeric column validation.
    """

    dataframe = pd.DataFrame(
        {
            "workload": [100, 120],
            "fatigue_score": [60, 70]
        }
    )

    validator = DataValidator()

    assert validator.validate_numeric_columns(
        dataframe,
        [
            "workload",
            "fatigue_score"
        ]
    )


def test_empty_dataframe():
    """
    Test empty dataframe handling.
    """

    dataframe = pd.DataFrame()

    validator = DataValidator()

    assert (
        validator.validate_dataframe(
            dataframe
        )
        is False
    )


def test_complete_validation_pipeline():
    """
    Test full validation workflow.
    """

    dataframe = pd.DataFrame(
        {
            "workload": [120, 110],
            "fatigue_score": [60, 70],
            "recovery_score": [80, 75]
        }
    )

    validator = DataValidator()

    result = validator.validate_dataframe(
        dataframe
    )

    assert result is True