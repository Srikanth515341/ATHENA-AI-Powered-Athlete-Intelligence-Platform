"""
Recovery Feature Engineering for ATHENA.

This module generates recovery-related features used
for injury prediction and athlete monitoring.

Generated Features
------------------
- Sleep Recovery Index
- Fatigue Recovery Ratio
- Recovery Trend
- Wellness Score
- Recovery Consistency
- Recovery Moving Average

Used by:
- Training Pipeline
- Injury Prediction Models
- Explainability Pipeline
"""

import pandas as pd
import numpy as np


class RecoveryFeatureEngineer:
    """
    Recovery feature generation utility.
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
        Generate recovery-based features.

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

        # Sleep Recovery Index
        dataframe["sleep_recovery_index"] = (
            dataframe["sleep_hours"]
            * dataframe["recovery_score"]
        ) / 100

        # Fatigue Recovery Ratio
        dataframe["fatigue_recovery_ratio"] = (
            dataframe["recovery_score"]
            /
            (
                dataframe["fatigue_score"]
                + 1e-6
            )
        )

        # Recovery Rolling Average
        dataframe["recovery_ma_7"] = (
            grouped["recovery_score"]
            .transform(
                lambda x: x.rolling(
                    window=7,
                    min_periods=1
                ).mean()
            )
        )

        # Recovery Trend
        dataframe["recovery_trend"] = (
            grouped["recovery_score"]
            .diff()
            .fillna(0)
        )

        # Fatigue Trend
        dataframe["fatigue_trend"] = (
            grouped["fatigue_score"]
            .diff()
            .fillna(0)
        )

        # Wellness Composite Score
        dataframe["wellness_score"] = (
            dataframe["sleep_quality"]
            + dataframe["mood_score"]
            + dataframe["recovery_score"]
            - dataframe["fatigue_score"]
            - dataframe["stress_score"]
            - dataframe["soreness_score"]
        ) / 6

        # Recovery Consistency
        dataframe["recovery_consistency"] = (
            grouped["recovery_score"]
            .transform(
                lambda x: x.rolling(
                    window=7,
                    min_periods=1
                ).std()
            )
        )

        dataframe[
            "recovery_consistency"
        ] = dataframe[
            "recovery_consistency"
        ].fillna(0)

        dataframe.replace(
            [np.inf, -np.inf],
            0,
            inplace=True
        )

        return dataframe

    @staticmethod
    def generated_features() -> list:
        """
        Return generated features.

        Returns
        -------
        list[str]
        """

        return [
            "sleep_recovery_index",
            "fatigue_recovery_ratio",
            "recovery_ma_7",
            "recovery_trend",
            "fatigue_trend",
            "wellness_score",
            "recovery_consistency"
        ]