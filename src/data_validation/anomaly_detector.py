"""
Anomaly Detection Module for ATHENA.

This module identifies abnormal records within athlete
training, wellness, performance, and medical datasets.

Detection Methods
-----------------
- Z-Score
- Interquartile Range (IQR)

Used by:
- Data Validation Layer
- Data Processing Pipeline
- Training Pipeline
"""

from typing import Dict
from typing import List

import numpy as np
import pandas as pd


class AnomalyDetector:
    """
    Dataset anomaly detection utility.
    """

    @staticmethod
    def z_score_outliers(
        dataframe: pd.DataFrame,
        columns: List[str],
        threshold: float = 3.0
    ) -> Dict[str, int]:
        """
        Detect outliers using z-score method.

        Parameters
        ----------
        dataframe : pd.DataFrame

        columns : List[str]

        threshold : float

        Returns
        -------
        Dict[str, int]
        """

        results = {}

        for column in columns:

            if column not in dataframe.columns:
                continue

            numeric_series = pd.to_numeric(
                dataframe[column],
                errors="coerce"
            )

            std_value = numeric_series.std()

            if std_value == 0 or pd.isna(std_value):
                results[column] = 0
                continue

            z_scores = (
                numeric_series -
                numeric_series.mean()
            ) / std_value

            outlier_count = int(
                np.abs(z_scores).gt(
                    threshold
                ).sum()
            )

            results[column] = outlier_count

        return results

    @staticmethod
    def iqr_outliers(
        dataframe: pd.DataFrame,
        columns: List[str]
    ) -> Dict[str, int]:
        """
        Detect outliers using IQR method.

        Parameters
        ----------
        dataframe : pd.DataFrame

        columns : List[str]

        Returns
        -------
        Dict[str, int]
        """

        results = {}

        for column in columns:

            if column not in dataframe.columns:
                continue

            numeric_series = pd.to_numeric(
                dataframe[column],
                errors="coerce"
            )

            q1 = numeric_series.quantile(0.25)
            q3 = numeric_series.quantile(0.75)

            iqr = q3 - q1

            lower_bound = q1 - (1.5 * iqr)
            upper_bound = q3 + (1.5 * iqr)

            outlier_count = int(
                (
                    (numeric_series < lower_bound)
                    |
                    (numeric_series > upper_bound)
                ).sum()
            )

            results[column] = outlier_count

        return results

    @staticmethod
    def anomaly_report(
        dataframe: pd.DataFrame,
        columns: List[str]
    ) -> Dict:
        """
        Generate combined anomaly report.

        Parameters
        ----------
        dataframe : pd.DataFrame

        columns : List[str]

        Returns
        -------
        Dict
        """

        zscore_results = (
            AnomalyDetector.z_score_outliers(
                dataframe=dataframe,
                columns=columns
            )
        )

        iqr_results = (
            AnomalyDetector.iqr_outliers(
                dataframe=dataframe,
                columns=columns
            )
        )

        return {
            "z_score_outliers": zscore_results,
            "iqr_outliers": iqr_results
        }