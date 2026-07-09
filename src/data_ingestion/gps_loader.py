"""
GPS Data Loader for ATHENA.

This module is responsible for loading athlete GPS data
from CSV files and performing initial validation.

Expected GPS Data Columns
-------------------------
- athlete_id
- session_date
- total_distance
- high_speed_distance
- sprint_distance
- acceleration_count
- deceleration_count
- max_speed
"""

from pathlib import Path

import pandas as pd

from src.utils.logger import get_logger


LOGGER = get_logger(__name__)


class GPSLoader:
    """
    GPS data ingestion service.
    """

    REQUIRED_COLUMNS = [
        "athlete_id",
        "session_date",
        "total_distance",
        "high_speed_distance",
        "sprint_distance",
        "acceleration_count",
        "deceleration_count",
        "max_speed"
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
                f"GPS data file not found: {self.file_path}"
            )

    def load(self) -> pd.DataFrame:
        """
        Load GPS dataset.

        Returns
        -------
        pd.DataFrame
            GPS data.
        """

        self.validate_file()

        LOGGER.info(
            "Loading GPS data from %s",
            self.file_path
        )

        dataframe = pd.read_csv(
            self.file_path
        )

        self.validate_columns(
            dataframe
        )

        dataframe["session_date"] = pd.to_datetime(
            dataframe["session_date"]
        )

        LOGGER.info(
            "GPS dataset loaded successfully. Rows=%s Columns=%s",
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
            Loaded dataframe.
        """

        missing_columns = [
            column
            for column in self.REQUIRED_COLUMNS
            if column not in dataframe.columns
        ]

        if missing_columns:
            raise ValueError(
                "Missing GPS columns: "
                f"{missing_columns}"
            )

    @staticmethod
    def summary(
        dataframe: pd.DataFrame
    ) -> dict:
        """
        Generate dataset summary.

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
            "date_range": {
                "start": str(
                    dataframe["session_date"].min()
                ),
                "end": str(
                    dataframe["session_date"].max()
                ),
            }
        }