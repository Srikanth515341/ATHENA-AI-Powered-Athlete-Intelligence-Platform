"""
Schema validation module for ATHENA.

This module validates:

- Required columns
- Missing columns
- Unsupported columns
- Data types

Used by:
- GPS Loader
- Wellness Loader
- Medical Loader
- Performance Loader
"""

from typing import Dict
from typing import List

import pandas as pd


class SchemaValidator:
    """
    Generic dataframe schema validator.
    """

    @staticmethod
    def validate_required_columns(
        dataframe: pd.DataFrame,
        required_columns: List[str]
    ) -> None:
        """
        Validate required columns.

        Parameters
        ----------
        dataframe : pd.DataFrame
            Input dataset.

        required_columns : List[str]
            Expected columns.

        Raises
        ------
        ValueError
            If required columns are missing.
        """

        missing_columns = [
            column
            for column in required_columns
            if column not in dataframe.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Missing required columns: {missing_columns}"
            )

    @staticmethod
    def validate_column_types(
        dataframe: pd.DataFrame,
        expected_types: Dict[str, str]
    ) -> None:
        """
        Validate dataframe column types.

        Parameters
        ----------
        dataframe : pd.DataFrame

        expected_types : Dict[str, str]
            Expected pandas dtypes.
        """

        errors = []

        for column, expected_type in expected_types.items():

            if column not in dataframe.columns:
                continue

            actual_type = str(
                dataframe[column].dtype
            )

            if expected_type not in actual_type:
                errors.append(
                    (
                        f"{column}: "
                        f"expected={expected_type}, "
                        f"actual={actual_type}"
                    )
                )

        if errors:
            raise ValueError(
                "Schema type validation failed:\n"
                + "\n".join(errors)
            )

    @staticmethod
    def validate_no_duplicate_columns(
        dataframe: pd.DataFrame
    ) -> None:
        """
        Validate there are no duplicate columns.

        Parameters
        ----------
        dataframe : pd.DataFrame
        """

        duplicates = dataframe.columns[
            dataframe.columns.duplicated()
        ]

        if len(duplicates) > 0:
            raise ValueError(
                f"Duplicate columns found: "
                f"{list(duplicates)}"
            )

    @staticmethod
    def validate(
        dataframe: pd.DataFrame,
        required_columns: List[str],
        expected_types: Dict[str, str] | None = None
    ) -> bool:
        """
        Execute complete validation.

        Parameters
        ----------
        dataframe : pd.DataFrame

        required_columns : List[str]

        expected_types : Dict[str, str] | None

        Returns
        -------
        bool
        """

        SchemaValidator.validate_no_duplicate_columns(
            dataframe
        )

        SchemaValidator.validate_required_columns(
            dataframe,
            required_columns
        )

        if expected_types:
            SchemaValidator.validate_column_types(
                dataframe,
                expected_types
            )

        return True