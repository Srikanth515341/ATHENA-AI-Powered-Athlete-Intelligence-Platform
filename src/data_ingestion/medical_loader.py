"""
Medical Data Loader for ATHENA.

This module loads athlete medical and injury history data.

Expected Columns
----------------
- athlete_id
- injury_date
- injury_type
- body_part
- severity
- recovery_days
- surgery_required
- return_to_play_date
"""

from pathlib import Path

import pandas as pd

from src.utils.logger import get_logger


LOGGER = get_logger(__name__)


class MedicalLoader:
    """
    Medical and injury history data ingestion service.
    """

    REQUIRED_COLUMNS = [
        "athlete_id",
        "injury_date",
        "injury_type",
        "body_part",
        "severity",
        "recovery_days",
        "surgery_required",
        "return_to_play_date"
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
                f"Medical data file not found: {self.file_path}"
            )

    def load(self) -> pd.DataFrame:
        """
        Load medical dataset.

        Returns
        -------
        pd.DataFrame
            Medical records dataframe.
        """

        self.validate_file()

        LOGGER.info(
            "Loading medical data from %s",
            self.file_path
        )

        dataframe = pd.read_csv(
            self.file_path
        )

        self.validate_columns(
            dataframe
        )

        dataframe["injury_date"] = pd.to_datetime(
            dataframe["injury_date"]
        )

        dataframe["return_to_play_date"] = pd.to_datetime(
            dataframe["return_to_play_date"],
            errors="coerce"
        )

        LOGGER.info(
            "Medical dataset loaded successfully. Rows=%s Columns=%s",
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
            Input dataframe.
        """

        missing_columns = [
            column
            for column in self.REQUIRED_COLUMNS
            if column not in dataframe.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Missing Medical columns: {missing_columns}"
            )

    @staticmethod
    def summary(
        dataframe: pd.DataFrame
    ) -> dict:
        """
        Generate medical dataset summary.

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
            "total_injuries": int(
                dataframe.shape[0]
            ),
            "average_recovery_days": float(
                dataframe["recovery_days"].mean()
            ),
            "unique_injury_types": int(
                dataframe["injury_type"].nunique()
            )
        }