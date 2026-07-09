"""
Missing Value Handler for ATHENA.

This module provides strategies for handling missing
values in athlete datasets.

Supported Strategies
--------------------
- Mean Imputation
- Median Imputation
- Mode Imputation
- Forward Fill
- Backward Fill
- Row Removal

Used by:
- Data Processing Pipeline
- Feature Engineering Pipeline
- Training Pipeline
"""

from typing import List

import pandas as pd


class MissingValueHandler:
    """
    Missing value processing utility.
    """

    @staticmethod
    def mean_imputation(
        dataframe: pd.DataFrame,
        columns: List[str]
    ) -> pd.DataFrame:
        """
        Replace missing values using mean.

        Parameters
        ----------
        dataframe : pd.DataFrame

        columns : List[str]

        Returns
        -------
        pd.DataFrame
        """

        dataframe = dataframe.copy()

        for column in columns:

            if column not in dataframe.columns:
                continue

            dataframe[column] = dataframe[column].fillna(
                dataframe[column].mean()
            )

        return dataframe

    @staticmethod
    def median_imputation(
        dataframe: pd.DataFrame,
        columns: List[str]
    ) -> pd.DataFrame:
        """
        Replace missing values using median.
        """

        dataframe = dataframe.copy()

        for column in columns:

            if column not in dataframe.columns:
                continue

            dataframe[column] = dataframe[column].fillna(
                dataframe[column].median()
            )

        return dataframe

    @staticmethod
    def mode_imputation(
        dataframe: pd.DataFrame,
        columns: List[str]
    ) -> pd.DataFrame:
        """
        Replace missing values using mode.
        """

        dataframe = dataframe.copy()

        for column in columns:

            if column not in dataframe.columns:
                continue

            modes = dataframe[column].mode()

            if len(modes) > 0:
                dataframe[column] = dataframe[column].fillna(
                    modes.iloc[0]
                )

        return dataframe

    @staticmethod
    def forward_fill(
        dataframe: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Forward fill missing values.
        """

        dataframe = dataframe.copy()

        return dataframe.ffill()

    @staticmethod
    def backward_fill(
        dataframe: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Backward fill missing values.
        """

        dataframe = dataframe.copy()

        return dataframe.bfill()

    @staticmethod
    def drop_missing_rows(
        dataframe: pd.DataFrame,
        threshold: float = 0.5
    ) -> pd.DataFrame:
        """
        Remove rows with excessive missing values.

        Parameters
        ----------
        dataframe : pd.DataFrame

        threshold : float
            Maximum allowed missing percentage.

        Returns
        -------
        pd.DataFrame
        """

        dataframe = dataframe.copy()

        minimum_non_null = int(
            dataframe.shape[1] * (1 - threshold)
        )

        return dataframe.dropna(
            thresh=minimum_non_null
        )

    @staticmethod
    def summary(
        dataframe: pd.DataFrame
    ) -> dict:
        """
        Generate missing value summary.

        Parameters
        ----------
        dataframe : pd.DataFrame

        Returns
        -------
        dict
        """

        total_missing = int(
            dataframe.isna().sum().sum()
        )

        missing_by_column = {
            column: int(count)
            for column, count in dataframe.isna().sum().items()
        }

        return {
            "total_missing_values": total_missing,
            "missing_by_column": missing_by_column
        }