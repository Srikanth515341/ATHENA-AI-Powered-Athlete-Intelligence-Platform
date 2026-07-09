"""
Data validation module for ATHENA.
"""

from typing import List

import pandas as pd


class DataValidator:
    """Simple dataframe validation helper for tests."""

    @staticmethod
    def check_missing_values(dataframe: pd.DataFrame) -> bool:
        """Return True when the dataframe has no missing values."""
        return bool(not dataframe.isna().any().any())

    @staticmethod
    def check_duplicates(dataframe: pd.DataFrame) -> int:
        """Return the number of duplicate rows."""
        return int(dataframe.duplicated().sum())

    @staticmethod
    def validate_columns(dataframe: pd.DataFrame, required_columns: List[str]) -> bool:
        """Return True when all required columns are present."""
        return all(column in dataframe.columns for column in required_columns)

    @staticmethod
    def validate_numeric_columns(dataframe: pd.DataFrame, columns: List[str]) -> bool:
        """Return True when the selected columns are numeric."""
        return all(pd.api.types.is_numeric_dtype(dataframe[column]) for column in columns if column in dataframe.columns)

    @staticmethod
    def validate_dataframe(dataframe: pd.DataFrame) -> bool:
        """Return True for a non-empty dataframe without missing values."""
        if dataframe.empty:
            return False
        return DataValidator.check_missing_values(dataframe)
