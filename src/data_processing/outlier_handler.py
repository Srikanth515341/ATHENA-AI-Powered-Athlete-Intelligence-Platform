"""
Outlier Handler for ATHENA.

This module provides outlier detection and treatment
strategies for athlete datasets.

Supported Methods
-----------------
- IQR Detection
- IQR Capping
- Z-Score Detection
- Outlier Removal

Used by:
- Data Processing Pipeline
- Feature Engineering
- Training Pipeline
"""

from typing import List

import numpy as np
import pandas as pd


class OutlierHandler:
    """
    Outlier detection and treatment utility.
    """

    @staticmethod
    def detect_iqr_outliers(
        dataframe: pd.DataFrame,
        column: str
    ) -> pd.Series:
        """
        Detect outliers using IQR.

        Parameters
        ----------
        dataframe : pd.DataFrame

        column : str

        Returns
        -------
        pd.Series
            Boolean mask of outliers.
        """

        q1 = dataframe[column].quantile(0.25)
        q3 = dataframe[column].quantile(0.75)

        iqr = q3 - q1

        lower_bound = q1 - (1.5 * iqr)
        upper_bound = q3 + (1.5 * iqr)

        return (
            (dataframe[column] < lower_bound)
            |
            (dataframe[column] > upper_bound)
        )

    @staticmethod
    def remove_iqr_outliers(
        dataframe: pd.DataFrame,
        columns: List[str]
    ) -> pd.DataFrame:
        """
        Remove IQR-based outliers.

        Parameters
        ----------
        dataframe : pd.DataFrame

        columns : List[str]

        Returns
        -------
        pd.DataFrame
        """

        cleaned_dataframe = dataframe.copy()

        for column in columns:

            if column not in cleaned_dataframe.columns:
                continue

            mask = OutlierHandler.detect_iqr_outliers(
                cleaned_dataframe,
                column
            )

            cleaned_dataframe = cleaned_dataframe[
                ~mask
            ]

        return cleaned_dataframe.reset_index(
            drop=True
        )

    @staticmethod
    def cap_iqr_outliers(
        dataframe: pd.DataFrame,
        columns: List[str]
    ) -> pd.DataFrame:
        """
        Cap outliers using IQR boundaries.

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

            q1 = dataframe[column].quantile(0.25)
            q3 = dataframe[column].quantile(0.75)

            iqr = q3 - q1

            lower_bound = q1 - (1.5 * iqr)
            upper_bound = q3 + (1.5 * iqr)

            dataframe[column] = dataframe[
                column
            ].clip(
                lower=lower_bound,
                upper=upper_bound
            )

        return dataframe

    @staticmethod
    def detect_zscore_outliers(
        dataframe: pd.DataFrame,
        column: str,
        threshold: float = 3.0
    ) -> pd.Series:
        """
        Detect outliers using z-score.

        Parameters
        ----------
        dataframe : pd.DataFrame

        column : str

        threshold : float

        Returns
        -------
        pd.Series
        """

        mean_value = dataframe[column].mean()
        std_value = dataframe[column].std()

        if std_value == 0:
            return pd.Series(
                [False] * len(dataframe),
                index=dataframe.index
            )

        z_scores = (
            dataframe[column] - mean_value
        ) / std_value

        return np.abs(
            z_scores
        ) > threshold

    @staticmethod
    def outlier_summary(
        dataframe: pd.DataFrame,
        columns: List[str]
    ) -> dict:
        """
        Generate outlier statistics.

        Parameters
        ----------
        dataframe : pd.DataFrame

        columns : List[str]

        Returns
        -------
        dict
        """

        summary = {}

        for column in columns:

            if column not in dataframe.columns:
                continue

            count = int(
                OutlierHandler
                .detect_iqr_outliers(
                    dataframe,
                    column
                )
                .sum()
            )

            summary[column] = count

        return summary