"""
DiCE Counterfactual Engine for ATHENA.

This module generates counterfactual explanations for
injury risk predictions.

Example
-------
Current Risk: 82%

Counterfactual:

- Reduce workload by 15%
- Increase sleep by 1.5 hours
- Improve recovery score by 10%

New Risk: 41%

Used by:
- Counterfactual Pipeline
- Dashboard
- AI Coach Assistant
"""

from pathlib import Path
from typing import Dict
from typing import List

import dice_ml
import pandas as pd

from src.utils.helpers import save_json
from src.utils.logger import get_logger


LOGGER = get_logger(__name__)


class DiCEEngine:
    """
    Counterfactual explanation service.
    """

    REPORT_DIRECTORY = Path(
        "reports/recommendations"
    )

    def __init__(
        self,
        model,
        training_dataframe: pd.DataFrame,
        outcome_column: str
    ):
        self.model = model
        self.training_dataframe = training_dataframe
        self.outcome_column = outcome_column

        self.data_interface = None
        self.model_interface = None
        self.dice = None

    def initialize(self) -> None:
        """
        Initialize DiCE engine.
        """

        self.data_interface = dice_ml.Data(
            dataframe=self.training_dataframe,
            continuous_features=[
                column
                for column in self.training_dataframe.columns
                if column != self.outcome_column
            ],
            outcome_name=self.outcome_column
        )

        self.model_interface = dice_ml.Model(
            model=self.model.get_model(),
            backend="sklearn"
        )

        self.dice = dice_ml.Dice(
            self.data_interface,
            self.model_interface,
            method="random"
        )

        LOGGER.info(
            "DiCE engine initialized"
        )

    def generate_counterfactuals(
        self,
        athlete_features: pd.DataFrame,
        total_cfs: int = 3
    ):
        """
        Generate counterfactual scenarios.

        Parameters
        ----------
        athlete_features : pd.DataFrame

        total_cfs : int

        Returns
        -------
        DiCE explanations
        """

        if self.dice is None:
            raise ValueError(
                "DiCE engine not initialized."
            )

        LOGGER.info(
            "Generating counterfactual explanations"
        )

        explanations = (
            self.dice.generate_counterfactuals(
                athlete_features,
                total_CFs=total_cfs,
                desired_class="opposite"
            )
        )

        return explanations

    def counterfactual_dataframe(
        self,
        explanations
    ) -> pd.DataFrame:
        """
        Convert explanations to dataframe.

        Parameters
        ----------
        explanations

        Returns
        -------
        pd.DataFrame
        """

        return (
            explanations
            .cf_examples_list[0]
            .final_cfs_df
        )

    def recommendation_report(
        self,
        explanations
    ) -> List[Dict]:
        """
        Generate recommendation report.

        Parameters
        ----------
        explanations

        Returns
        -------
        List[Dict]
        """

        dataframe = self.counterfactual_dataframe(
            explanations
        )

        recommendations = []

        for _, row in dataframe.iterrows():

            recommendations.append(
                row.to_dict()
            )

        return recommendations

    def save_report(
        self,
        report: Dict,
        filename: str
    ) -> str:
        """
        Save counterfactual report.

        Parameters
        ----------
        report : Dict

        filename : str

        Returns
        -------
        str
        """

        self.REPORT_DIRECTORY.mkdir(
            parents=True,
            exist_ok=True
        )

        file_path = (
            self.REPORT_DIRECTORY
            /
            filename
        )

        save_json(
            report,
            file_path
        )

        LOGGER.info(
            "Counterfactual report saved: %s",
            file_path
        )

        return str(file_path)

    def generate_and_save(
        self,
        athlete_features: pd.DataFrame,
        filename: str,
        total_cfs: int = 3
    ) -> str:
        """
        Complete counterfactual workflow.

        Parameters
        ----------
        athlete_features : pd.DataFrame

        filename : str

        total_cfs : int

        Returns
        -------
        str
        """

        explanations = (
            self.generate_counterfactuals(
                athlete_features,
                total_cfs
            )
        )

        report = {
            "counterfactual_recommendations":
                self.recommendation_report(
                    explanations
                )
        }

        return self.save_report(
            report,
            filename
        )