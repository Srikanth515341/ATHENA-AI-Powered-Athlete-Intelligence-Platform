"""
Workload Feature Engineering for ATHENA.

This module creates workload-based features commonly used
in sports analytics and injury prediction.

Generated Features
------------------
- Acute Workload
- Chronic Workload
- ACWR (Acute Chronic Workload Ratio)
- Workload Delta
- Rolling Workload Average

Used by:
- Training Pipeline
- Injury Prediction Models
- Explainability Pipeline
"""

import numpy as np
import pandas as pd


class WorkloadFeatureEngineer:
    """
    Workload feature generation utility.
    """

    def __init__(
        self,
        athlete_column: str = "athlete_id",
        workload_column: str = "workload",
        date_column: str = "session_date"
    ):
        self.athlete_column = athlete_column
        self.workload_column = workload_column
        self.date_column = date_column

    def generate_features(
        self,
        dataframe: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Generate workload-based features.

        Parameters
        ----------
        dataframe : pd.DataFrame

        Returns
        -------
        pd.DataFrame
        """

        dataframe = dataframe.copy()

        dataframe = dataframe.sort_values(
            by=[
                self.athlete_column,
                self.date_column
            ]
        )

        grouped = dataframe.groupby(
            self.athlete_column
        )

        # Acute Workload (7 Days)
        dataframe["acute_workload"] = (
            grouped[self.workload_column]
            .transform(
                lambda x: (
                    x.rolling(
                        window=7,
                        min_periods=1
                    )
                    .mean()
                )
            )
        )

        # Chronic Workload (28 Days)
        dataframe["chronic_workload"] = (
            grouped[self.workload_column]
            .transform(
                lambda x: (
                    x.rolling(
                        window=28,
                        min_periods=1
                    )
                    .mean()
                )
            )
        )

        # ACWR
        dataframe["acwr"] = (
            dataframe["acute_workload"] /
            (
                dataframe["chronic_workload"]
                + 1e-6
            )
        )

        # Daily Workload Change
        dataframe["workload_delta"] = (
            grouped[self.workload_column]
            .diff()
            .fillna(0)
        )

        # 14-Day Rolling Workload
        dataframe["rolling_workload_14d"] = (
            grouped[self.workload_column]
            .transform(
                lambda x: (
                    x.rolling(
                        window=14,
                        min_periods=1
                    )
                    .mean()
                )
            )
        )

        # 7-Day Rolling Standard Deviation
        dataframe["workload_variability"] = (
            grouped[self.workload_column]
            .transform(
                lambda x: (
                    x.rolling(
                        window=7,
                        min_periods=1
                    )
                    .std()
                )
            )
        )

        dataframe[
            "workload_variability"
        ] = dataframe[
            "workload_variability"
        ].fillna(0)

        # Cumulative Workload
        dataframe["cumulative_workload"] = (
            grouped[self.workload_column]
            .cumsum()
        )

        # Monotony Index
        dataframe["workload_monotony"] = (
            dataframe["acute_workload"]
            /
            (
                dataframe["workload_variability"]
                + 1e-6
            )
        )

        dataframe.replace(
            [np.inf, -np.inf],
            0,
            inplace=True
        )

        return dataframe

    @staticmethod
    def generated_features() -> list[str]:
        """Return generated feature names.

        Returns
        -------
        list[str]
        """

        return [
            "acute_workload",
            "chronic_workload",
            "acwr",
            "workload_delta",
            "rolling_workload_14d",
            "workload_variability",
            "cumulative_workload",
            "workload_monotony"
        ]