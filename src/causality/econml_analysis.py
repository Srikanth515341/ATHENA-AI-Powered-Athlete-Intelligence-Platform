"""
EconML Causal Analysis Module for ATHENA.

This module estimates treatment effects using Microsoft's
EconML framework.

Example Questions
-----------------
- How much does workload impact injury risk?
- How much does recovery score reduce injury probability?
- What is the effect of sleep hours on injury outcomes?

Used by:
- Causality Pipeline
- Dashboard
- AI Coach Assistant
"""

from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
from econml.dml import LinearDML
from sklearn.ensemble import RandomForestRegressor

from src.utils.helpers import save_json
from src.utils.logger import get_logger


LOGGER = get_logger(__name__)


class EconMLAnalysis:
    """
    EconML treatment effect estimation service.
    """

    REPORT_DIRECTORY = Path(
        "reports/causality"
    )

    def __init__(
        self,
        dataframe: pd.DataFrame,
        treatment_column: str,
        outcome_column: str,
        feature_columns: list[str]
    ):
        self.dataframe = dataframe
        self.treatment_column = treatment_column
        self.outcome_column = outcome_column
        self.feature_columns = feature_columns

        self.estimator = None
        self.treatment_effects = None

    def build_estimator(self) -> None:
        """
        Initialize EconML DML estimator.
        """

        self.estimator = LinearDML(
            model_y=RandomForestRegressor(
                n_estimators=100,
                random_state=42
            ),
            model_t=RandomForestRegressor(
                n_estimators=100,
                random_state=42
            ),
            random_state=42
        )

        LOGGER.info(
            "EconML estimator initialized"
        )

    def estimate_effect(self):
        """
        Estimate treatment effects.

        Returns
        -------
        ndarray
        """

        if self.estimator is None:
            raise ValueError(
                "Estimator has not been initialized."
            )

        x = self.dataframe[
            self.feature_columns
        ]

        t = self.dataframe[
            self.treatment_column
        ]

        y = self.dataframe[
            self.outcome_column
        ]

        self.estimator.fit(
            Y=y,
            T=t,
            X=x
        )

        self.treatment_effects = (
            self.estimator.effect(x)
        )

        LOGGER.info(
            "Treatment effect estimation completed"
        )

        return self.treatment_effects

    def average_treatment_effect(self) -> float:
        """
        Calculate average treatment effect.

        Returns
        -------
        float
        """

        if self.treatment_effects is None:
            raise ValueError(
                "Treatment effects not estimated."
            )

        # Convert to numpy array if it's a list
        effects = self.treatment_effects
        if isinstance(effects, list):
            effects = np.array(effects)
        
        return float(
            effects.mean()
        )

    def generate_report(self) -> Dict:
        """
        Generate causal analysis report.

        Returns
        -------
        Dict
        """

        return {
            "method": "econml_linear_dml",
            "treatment": self.treatment_column,
            "outcome": self.outcome_column,
            "average_treatment_effect":
                self.average_treatment_effect(),
            "sample_size":
                int(
                    len(
                        self.dataframe
                    )
                )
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
            "EconML report saved: %s",
            file_path
        )

        return str(file_path)

    def run(
        self,
        save_filename: str | None = None
    ) -> Dict:
        """
        Execute complete EconML workflow.

        Parameters
        ----------
        save_filename : str | None

        Returns
        -------
        Dict
        """

        self.build_estimator()

        self.estimate_effect()

        report = self.generate_report()

        if save_filename:
            self.save_report(
                save_filename
            )

        return report