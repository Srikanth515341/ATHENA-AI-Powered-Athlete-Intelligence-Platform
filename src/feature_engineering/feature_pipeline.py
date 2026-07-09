"""
Feature Engineering Pipeline for ATHENA.

This module orchestrates all feature engineering steps.

Pipeline Components
-------------------
- Workload Features
- Recovery Features
- Fatigue Features

Used by:
- Training Pipeline
- Prediction Pipeline
- Explainability Pipeline
"""

from typing import List

import pandas as pd

from src.feature_engineering.workload_features import (
    WorkloadFeatureEngineer
)
from src.feature_engineering.recovery_features import (
    RecoveryFeatureEngineer
)
from src.feature_engineering.fatigue_features import (
    FatigueFeatureEngineer
)
from src.utils.logger import get_logger


LOGGER = get_logger(__name__)


class FeatureEngineeringPipeline:
    """
    End-to-end feature engineering pipeline.
    """

    def __init__(self):
        self.workload_engineer = (
            WorkloadFeatureEngineer()
        )

        self.recovery_engineer = (
            RecoveryFeatureEngineer()
        )

        self.fatigue_engineer = (
            FatigueFeatureEngineer()
        )

    def run(
        self,
        dataframe: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Execute full feature engineering pipeline.

        Parameters
        ----------
        dataframe : pd.DataFrame

        Returns
        -------
        pd.DataFrame
        """

        LOGGER.info(
            "Starting feature engineering pipeline"
        )

        engineered_dataframe = dataframe.copy()

        engineered_dataframe = (
            self.workload_engineer.generate_features(
                engineered_dataframe
            )
        )

        LOGGER.info(
            "Workload features generated"
        )

        engineered_dataframe = (
            self.recovery_engineer.generate_features(
                engineered_dataframe
            )
        )

        LOGGER.info(
            "Recovery features generated"
        )

        engineered_dataframe = (
            self.fatigue_engineer.generate_features(
                engineered_dataframe
            )
        )

        LOGGER.info(
            "Fatigue features generated"
        )

        LOGGER.info(
            (
                "Feature engineering completed. "
                "Rows=%s Columns=%s"
            ),
            engineered_dataframe.shape[0],
            engineered_dataframe.shape[1]
        )

        return engineered_dataframe

    @staticmethod
    def generated_feature_names() -> List[str]:
        """Return all generated feature names.

        Returns
        -------
        List[str]
        """

        return (
            WorkloadFeatureEngineer.generated_features()
            +
            RecoveryFeatureEngineer.generated_features()
            +
            FatigueFeatureEngineer.generated_features()
        )