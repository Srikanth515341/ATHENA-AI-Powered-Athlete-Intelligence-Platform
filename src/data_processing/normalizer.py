"""
Data Normalization Module for ATHENA.

This module provides feature scaling and normalization
utilities for machine learning pipelines.

Supported Methods
-----------------
- Standard Scaling
- Min-Max Scaling
- Robust Scaling

Used by:
- Data Processing Pipeline
- Feature Engineering Pipeline
- Model Training Pipeline
"""

from typing import List
from typing import Tuple

import pandas as pd

from sklearn.preprocessing import (
    StandardScaler,
    MinMaxScaler,
    RobustScaler
)


class DataNormalizer:
    """
    Data normalization utility class.
    """

    @staticmethod
    def standard_scale(
        dataframe: pd.DataFrame,
        columns: List[str]
    ) -> Tuple[pd.DataFrame, StandardScaler]:
        """
        Apply standard scaling.

        Parameters
        ----------
        dataframe : pd.DataFrame

        columns : List[str]

        Returns
        -------
        Tuple[pd.DataFrame, StandardScaler]
        """

        dataframe = dataframe.copy()

        scaler = StandardScaler()

        dataframe[columns] = scaler.fit_transform(
            dataframe[columns]
        )

        return dataframe, scaler

    @staticmethod
    def minmax_scale(
        dataframe: pd.DataFrame,
        columns: List[str]
    ) -> Tuple[pd.DataFrame, MinMaxScaler]:
        """
        Apply min-max scaling.

        Parameters
        ----------
        dataframe : pd.DataFrame

        columns : List[str]

        Returns
        -------
        Tuple[pd.DataFrame, MinMaxScaler]
        """

        dataframe = dataframe.copy()

        scaler = MinMaxScaler()

        dataframe[columns] = scaler.fit_transform(
            dataframe[columns]
        )

        return dataframe, scaler

    @staticmethod
    def robust_scale(
        dataframe: pd.DataFrame,
        columns: List[str]
    ) -> Tuple[pd.DataFrame, RobustScaler]:
        """
        Apply robust scaling.

        Parameters
        ----------
        dataframe : pd.DataFrame

        columns : List[str]

        Returns
        -------
        Tuple[pd.DataFrame, RobustScaler]
        """

        dataframe = dataframe.copy()

        scaler = RobustScaler()

        dataframe[columns] = scaler.fit_transform(
            dataframe[columns]
        )

        return dataframe, scaler

    @staticmethod
    def transform(
        dataframe: pd.DataFrame,
        columns: List[str],
        scaler
    ) -> pd.DataFrame:
        """
        Transform dataset using a
        pre-fitted scaler.

        Parameters
        ----------
        dataframe : pd.DataFrame

        columns : List[str]

        scaler
            Previously fitted scaler.

        Returns
        -------
        pd.DataFrame
        """

        dataframe = dataframe.copy()

        dataframe[columns] = scaler.transform(
            dataframe[columns]
        )

        return dataframe

    @staticmethod
    def normalize(
        dataframe: pd.DataFrame,
        columns: List[str],
        method: str = "standard"
    ):
        """
        Normalize dataframe.

        Parameters
        ----------
        dataframe : pd.DataFrame

        columns : List[str]

        method : str
            standard | minmax | robust

        Returns
        -------
        Tuple[pd.DataFrame, scaler]
        """

        if method == "standard":
            return DataNormalizer.standard_scale(
                dataframe,
                columns
            )

        if method == "minmax":
            return DataNormalizer.minmax_scale(
                dataframe,
                columns
            )

        if method == "robust":
            return DataNormalizer.robust_scale(
                dataframe,
                columns
            )

        raise ValueError(
            f"Unsupported normalization method: {method}"
        )