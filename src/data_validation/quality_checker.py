"""
Data Quality Checker for ATHENA.

This module performs dataset quality validation such as:

- Missing value analysis
- Duplicate record analysis
- Constant column detection
- Numeric range validation
- Dataset quality reporting

Used by:
- Data Ingestion
- Data Validation Pipeline
- Training Pipeline
"""

from typing import Dict

import pandas as pd


class QualityChecker:
    """
    Dataset quality assessment utility.
    """

    @staticmethod
    def missing_values_report(
        dataframe: pd.DataFrame
    ) -> Dict[str, float]:
        """
        Calculate missing value percentage.

        Parameters
        ----------
        dataframe : pd.DataFrame

        Returns
        -------
        Dict[str, float]
        """

        return {
            column: round(
                (
                    dataframe[column]
                    .isna()
                    .mean()
                ) * 100,
                2
            )
            for column in dataframe.columns
        }

    @staticmethod
    def duplicate_rows_count(
        dataframe: pd.DataFrame
    ) -> int:
        """
        Count duplicate rows.

        Parameters
        ----------
        dataframe : pd.DataFrame

        Returns
        -------
        int
        """

        return int(
            dataframe.duplicated().sum()
        )

    @staticmethod
    def constant_columns(
        dataframe: pd.DataFrame
    ) -> list[str]:
        """
        Identify columns containing
        only one unique value.

        Parameters
        ----------
        dataframe : pd.DataFrame

        Returns
        -------
        list[str]
        """

        return [
            column
            for column in dataframe.columns
            if dataframe[column].nunique(
                dropna=False
            ) <= 1
        ]

    @staticmethod
    def numeric_summary(
        dataframe: pd.DataFrame
    ) -> Dict:
        """
        Generate statistical summary
        for numeric columns.

        Parameters
        ----------
        dataframe : pd.DataFrame

        Returns
        -------
        Dict
        """

        numeric_columns = dataframe.select_dtypes(
            include=["number"]
        )

        return (
            numeric_columns
            .describe()
            .to_dict()
        )

    @staticmethod
    def validate_numeric_ranges(
        dataframe: pd.DataFrame,
        ranges: Dict[str, tuple]
    ) -> Dict[str, int]:
        """
        Validate numeric ranges.

        Parameters
        ----------
        dataframe : pd.DataFrame

        ranges : Dict[str, tuple]
            Example:
            {
                "sleep_hours": (0, 24),
                "fatigue_score": (0, 100)
            }

        Returns
        -------
        Dict[str, int]
            Number of invalid values
            per column.
        """

        results = {}

        for column, (
            minimum,
            maximum
        ) in ranges.items():

            if column not in dataframe.columns:
                continue

            invalid_count = dataframe[
                (dataframe[column] < minimum)
                | (dataframe[column] > maximum)
            ].shape[0]

            results[column] = int(
                invalid_count
            )

        return results

    @staticmethod
    def quality_report(
        dataframe: pd.DataFrame
    ) -> Dict:
        """
        Generate complete dataset
        quality report.

        Parameters
        ----------
        dataframe : pd.DataFrame

        Returns
        -------
        Dict
        """

        return {
            "rows": int(
                dataframe.shape[0]
            ),
            "columns": int(
                dataframe.shape[1]
            ),
            "missing_values": (
                QualityChecker
                .missing_values_report(
                    dataframe
                )
            ),
            "duplicate_rows": (
                QualityChecker
                .duplicate_rows_count(
                    dataframe
                )
            ),
            "constant_columns": (
                QualityChecker
                .constant_columns(
                    dataframe
                )
            )
        }