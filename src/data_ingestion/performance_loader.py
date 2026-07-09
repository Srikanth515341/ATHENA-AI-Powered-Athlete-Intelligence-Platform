"""
Performance Data Loader for ATHENA.

This module loads athlete performance metrics data.

Expected Columns
----------------
- athlete_id
- session_date
- performance_score
- sprint_time
- agility_score
- endurance_score
- strength_score
- jump_height
- match_rating
"""

from pathlib import Path

import pandas as pd

from src.utils.logger import get_logger


LOGGER = get_logger(__name__)


class PerformanceLoader:
    """
    Athlete performance data ingestion service.
    """

    REQUIRED_COLUMNS = [
        "athlete_id",
        "session_date",
        "performance_score",
        "sprint_time",
        "agility_score",
        "endurance_score",
        "strength_score",
        "jump_height",
        "match_rating"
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
                f"Performance data file not found: "
                f"{self.file_path}"
            )

    def load(self) -> pd.DataFrame:
        """
        Load performance dataset.

        Returns
        -------
        pd.DataFrame
            Performance dataset.
        """

        self.validate_file()

        LOGGER.info(
            "Loading performance data from %s",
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
            (
                "Performance dataset loaded successfully. "
                "Rows=%s Columns=%s"
            ),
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
            Loaded dataset.
        """

        missing_columns = [
            column
            for column in self.REQUIRED_COLUMNS
            if column not in dataframe.columns
        ]

        if missing_columns:
            raise ValueError(
                "Missing Performance columns: "
                f"{missing_columns}"
            )

    @staticmethod
    def summary(
        dataframe: pd.DataFrame
    ) -> dict:
        """
        Generate performance dataset summary.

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
            "average_performance_score": float(
                dataframe["performance_score"].mean()
            ),
            "average_match_rating": float(
                dataframe["match_rating"].mean()
            ),
            "average_strength_score": float(
                dataframe["strength_score"].mean()
            ),
            "average_endurance_score": float(
                dataframe["endurance_score"].mean()
            )
        }