"""
Preprocessing Pipeline for ATHENA.

This module orchestrates the complete data preprocessing
workflow before feature engineering and model training.

Pipeline Steps
--------------
1. Missing Value Handling
2. Outlier Treatment
3. Feature Scaling

Used by:
- Training Pipeline
- Prediction Pipeline
- Feature Engineering Pipeline
"""

from typing import List
from typing import Tuple

import pandas as pd

from src.data_processing.missing_handler import (
    MissingValueHandler
)
from src.data_processing.outlier_handler import (
    OutlierHandler
)
from src.data_processing.normalizer import (
    DataNormalizer
)
from src.utils.logger import get_logger


LOGGER = get_logger(__name__)


class PreprocessingPipeline:
    """
    End-to-end preprocessing pipeline.
    """

    def __init__(
        self,
        scaling_method: str = "standard"
    ):
        self.scaling_method = scaling_method
        self.scaler = None

    def process(
        self,
        dataframe: pd.DataFrame,
        numeric_columns: List[str],
        categorical_columns: List[str] | None = None
    ) -> Tuple[pd.DataFrame, object]:
        """
        Execute preprocessing workflow.

        Parameters
        ----------
        dataframe : pd.DataFrame

        numeric_columns : List[str]

        categorical_columns : List[str] | None

        Returns
        -------
        Tuple[pd.DataFrame, object]
            Processed dataframe and fitted scaler.
        """

        LOGGER.info(
            "Starting preprocessing pipeline"
        )

        processed_dataframe = dataframe.copy()

        categorical_columns = (
            categorical_columns or []
        )

        # Numeric missing values
        processed_dataframe = (
            MissingValueHandler.median_imputation(
                processed_dataframe,
                numeric_columns
            )
        )

        # Categorical missing values
        processed_dataframe = (
            MissingValueHandler.mode_imputation(
                processed_dataframe,
                categorical_columns
            )
        )

        LOGGER.info(
            "Missing value handling completed"
        )

        # Outlier treatment
        processed_dataframe = (
            OutlierHandler.cap_iqr_outliers(
                processed_dataframe,
                numeric_columns
            )
        )

        LOGGER.info(
            "Outlier treatment completed"
        )

        # Normalization
        (
            processed_dataframe,
            self.scaler
        ) = DataNormalizer.normalize(
            dataframe=processed_dataframe,
            columns=numeric_columns,
            method=self.scaling_method
        )

        LOGGER.info(
            "Feature scaling completed"
        )

        LOGGER.info(
            (
                "Preprocessing completed. "
                "Rows=%s Columns=%s"
            ),
            processed_dataframe.shape[0],
            processed_dataframe.shape[1]
        )

        return (
            processed_dataframe,
            self.scaler
        )

    def transform(
        self,
        dataframe: pd.DataFrame,
        numeric_columns: List[str]
    ) -> pd.DataFrame:
        """
        Transform new data using
        previously trained scaler.

        Parameters
        ----------
        dataframe : pd.DataFrame

        numeric_columns : List[str]

        Returns
        -------
        pd.DataFrame
        """

        if self.scaler is None:
            raise ValueError(
                "Scaler has not been fitted."
            )

        return DataNormalizer.transform(
            dataframe=dataframe,
            columns=numeric_columns,
            scaler=self.scaler
        )