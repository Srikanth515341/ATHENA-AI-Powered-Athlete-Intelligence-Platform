"""
DoWhy Causal Analysis Module for ATHENA.

This module performs causal inference analysis using
Microsoft DoWhy.

Example Questions
-----------------
- Does workload cause injuries?
- Does recovery score reduce injury risk?
- Does fatigue increase injury probability?

Used by:
- Causality Pipeline
- Dashboard
- AI Coach Assistant
"""

from typing import Dict
from pathlib import Path

import pandas as pd
from dowhy import CausalModel

from src.utils.logger import get_logger
from src.utils.helpers import save_json


LOGGER = get_logger(__name__)


class DoWhyAnalysis:
    """
    DoWhy causal inference service.
    """

    REPORT_DIRECTORY = Path(
        "reports/causality"
    )

    def __init__(
        self,
        dataframe: pd.DataFrame,
        treatment: str,
        outcome: str,
        common_causes: list[str]
    ):
        self.dataframe = dataframe
        self.treatment = treatment
        self.outcome = outcome
        self.common_causes = common_causes

        self.model = None
        self.identified_estimand = None
        self.estimate = None

    def build_model(self) -> None:
        """
        Build DoWhy causal model.
        """

        LOGGER.info(
            "Building causal model"
        )

        self.model = CausalModel(
            data=self.dataframe,
            treatment=self.treatment,
            outcome=self.outcome,
            common_causes=self.common_causes
        )

    def identify_effect(self):
        """
        Identify causal effect.

        Returns
        -------
        Identified estimand
        """

        if self.model is None:
            raise ValueError(
                "Causal model has not been built."
            )

        self.identified_estimand = (
            self.model.identify_effect(
                proceed_when_unidentifiable=True
            )
        )

        return self.identified_estimand

    def estimate_effect(self):
        """
        Estimate causal effect.

        Returns
        -------
        Causal estimate
        """

        if self.identified_estimand is None:
            raise ValueError(
                "Effect has not been identified."
            )

        self.estimate = (
            self.model.estimate_effect(
                self.identified_estimand,
                method_name=
                "backdoor.linear_regression"
            )
        )

        return self.estimate

    def refute_effect(self):
        """
        Validate causal estimate.

        Returns
        -------
        Refutation result
        """

        if self.estimate is None:
            raise ValueError(
                "Effect has not been estimated."
            )

        return self.model.refute_estimate(
            self.identified_estimand,
            self.estimate,
            method_name=
            "random_common_cause"
        )

    def generate_report(self) -> Dict:
        """
        Generate causal analysis report.

        Returns
        -------
        Dict
        """

        if self.estimate is None:
            raise ValueError(
                "No causal estimate available."
            )

        return {
            "treatment": self.treatment,
            "outcome": self.outcome,
            "causal_effect": float(
                self.estimate.value
            ),
            "method":
            "backdoor.linear_regression"
        }

    def save_report(
        self,
        filename: str
    ) -> str:
        """
        Save causal report.

        Parameters
        ----------
        filename : str

        Returns
        -------
        str
        """

        self.REPORT_DIRECTORY.mkdir(
            parents=True,
            exist_ok=True
        )

        report = self.generate_report()

        file_path = (
            self.REPORT_DIRECTORY
            / filename
        )

        save_json(
            report,
            file_path
        )

        LOGGER.info(
            "Causal report saved: %s",
            file_path
        )

        return str(file_path)

    def run(
        self,
        save_filename: str | None = None
    ) -> Dict:
        """
        Execute complete DoWhy workflow.

        Parameters
        ----------
        save_filename : str | None

        Returns
        -------
        Dict
        """

        self.build_model()

        self.identify_effect()

        self.estimate_effect()

        report = self.generate_report()

        if save_filename:
            self.save_report(
                save_filename
            )

        return report