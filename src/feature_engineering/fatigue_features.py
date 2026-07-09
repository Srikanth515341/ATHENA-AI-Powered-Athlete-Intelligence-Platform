"""
Fatigue Feature Engineering for ATHENA.

This module generates fatigue-related features used
for injury risk prediction and athlete monitoring.

Generated Features
------------------
- Fatigue Load Index
- Cumulative Fatigue
- Fatigue Trend
- Fatigue Moving Average
- Fatigue Volatility
- Recovery Fatigue Balance
- Fatigue Risk Score

Used by:
- Training Pipeline
- Injury Prediction Models
- Explainability Pipeline
"""

import numpy as np
import pandas as pd


class FatigueFeatureEngineer:
    """
    Fatigue feature generation utility.
    """

    def __init__(
        self,
        athlete_column: str = "athlete_id"
    ):
        self.athlete_column = athlete_column

    def generate_features(
        self,
        dataframe: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Generate fatigue features.

        Parameters
        ----------
        dataframe : pd.DataFrame

        Returns
        -------
        pd.DataFrame
        """

        dataframe = dataframe.copy()

        grouped = dataframe.groupby(
            self.athlete_column
        )

        # Fatigue Moving Average
        dataframe["fatigue_ma_7"] = (
            grouped["fatigue_score"]
            .transform(
                lambda x: x.rolling(
                    window=7,
                    min_periods=1
                ).mean()
            )
        )

        # Cumulative Fatigue
        dataframe["cumulative_fatigue"] = (
            grouped["fatigue_score"]
            .cumsum()
        )

        # Fatigue Trend
        dataframe["fatigue_change"] = (
            grouped["fatigue_score"]
            .diff()
            .fillna(0)
        )

        # Fatigue Volatility
        dataframe["fatigue_volatility"] = (
            grouped["fatigue_score"]
            .transform(
                lambda x: x.rolling(
                    window=7,
                    min_periods=1
                ).std()
            )
        )

        dataframe["fatigue_volatility"] = (
            dataframe["fatigue_volatility"]
            .fillna(0)
        )

        # Recovery-Fatigue Balance
        dataframe["recovery_fatigue_balance"] = (
            dataframe["recovery_score"]
            - dataframe["fatigue_score"]
        )

        # Fatigue Load Index
        dataframe["fatigue_load_index"] = (
            dataframe["fatigue_score"]
            * dataframe["workload"]
        )

        # Fatigue Risk Score
        dataframe["fatigue_risk_score"] = (
            (
                dataframe["fatigue_score"]
                +
                dataframe["stress_score"]
                +
                dataframe["soreness_score"]
            )
            / 3
        )

        # Fatigue-to-Sleep Ratio
        dataframe["fatigue_sleep_ratio"] = (
            dataframe["fatigue_score"]
            /
            (
                dataframe["sleep_hours"]
                + 1e-6
            )
        )

        dataframe.replace(
            [np.inf, -np.inf],
            0,
            inplace=True
        )

        dataframe.fillna(
            0,
            inplace=True
        )

        return dataframe

    @staticmethod
    def generated_features() -> list:
        """
        Return generated feature names.

        Returns
        -------
        list[str]
        """

        return [
            "fatigue_ma_7",
            "cumulative_fatigue",
            "fatigue_change",
            "fatigue_volatility",
            "recovery_fatigue_balance",
            "fatigue_load_index",
            "fatigue_risk_score",
            "fatigue_sleep_ratio"
        ]