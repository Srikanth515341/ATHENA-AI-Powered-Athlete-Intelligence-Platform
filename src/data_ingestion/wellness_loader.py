"""
Wellness Data Loader for ATHENA.

This module loads athlete wellness and recovery data.

Expected Columns
----------------
- athlete_id
- date
- sleep_hours
- sleep_quality
- fatigue_score
- soreness_score
- stress_score
- mood_score
- recovery_score
"""

from pathlib import Path

import pandas as pd

from src.utils.logger import get_logger


LOGGER = get_logger(__name__)


class WellnessLoader:
    """
    Wellness data ingestion service.
    """

    REQUIRED_COLUMNS = [
        "athlete_id",
        "date",
        "sleep_hours",
        "sleep_quality",
        "fatigue_score",
        "soreness_score",
        "stress_score",
        "mood_score",
        "recovery_score"
    ]

    def __init__(
        self,
        file_path: str | Path
    ):
        self.file_path = Path(file_path)

    def validate_file(self) -> None:
        """
        Validate file existence.
        """

        if not self.file_path.exists():
            raise FileNotFoundError(
                f"Wellness data file not found: {self.file_path}"
            )

    def load(self) -> pd.DataFrame:
        """
        Load wellness data.

        Returns
        -------
        pd.DataFrame
            Wellness dataset.
        """

        self.validate_file()

        LOGGER.info(
            "Loading wellness data from %s",
            self.file_path
        )

        dataframe = pd.read_csv(
            self.file_path
        )

        self.validate_columns(
            dataframe
        )

        dataframe["date"] = pd.to_datetime(
            dataframe["date"]
        )

        LOGGER.info(
            "Wellness dataset loaded successfully. Rows=%s Columns=%s",
            dataframe.shape[0],
            dataframe.shape[1]
        )

        return dataframe

    def validate_columns(
        self,
        dataframe: pd.DataFrame
    ) -> None:
        """
        Validate expected schema.

        Parameters
        ----------
        dataframe : pd.DataFrame
            Input dataset.
        """

        missing_columns = [
            column
            for column in self.REQUIRED_COLUMNS
            if column not in dataframe.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Missing Wellness columns: {missing_columns}"
            )

    @staticmethod
    def summary(
        dataframe: pd.DataFrame
    ) -> dict:
        """
        Generate wellness dataset summary.

        Parameters
        ----------
        dataframe : pd.DataFrame

        Returns
        -------
        dict
        """

        return {
            "rows": int(dataframe.shape[0]),
            "columns": int(dataframe.shape[1]),
            "unique_athletes": int(
                dataframe["athlete_id"].nunique()
            ),
            "average_sleep_hours": float(
                dataframe["sleep_hours"].mean()
            ),
            "average_recovery_score": float(
                dataframe["recovery_score"].mean()
            ),
            "average_fatigue_score": float(
                dataframe["fatigue_score"].mean()
            )
        }