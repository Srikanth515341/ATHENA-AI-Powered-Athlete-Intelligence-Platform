"""
Explainability Pipeline for ATHENA.

This pipeline executes the complete explainability workflow:

1. Load Trained Model
2. Initialize SHAP Explainer
3. Generate SHAP Values
4. Generate Global Explanations
5. Generate Athlete Explanations
6. Generate Explainability Reports

Used by:
- Dashboard
- Coach Assistant
- Explainability Module
"""

from typing import Dict

import pandas as pd

from src.explainability.shap_explainer import (
    SHAPExplainer
)
from src.explainability.report_generator import (
    ExplainabilityReportGenerator
)
from src.utils.logger import (
    get_logger
)


LOGGER = get_logger(__name__)


class ExplainabilityPipeline:
    """
    ATHENA explainability pipeline.
    """

    def __init__(
        self,
        model
    ):
        self.model = model

        self.shap_explainer = (
            SHAPExplainer(
                model=model
            )
        )

        self.report_generator = (
            ExplainabilityReportGenerator()
        )

    def initialize(
        self,
        background_data: pd.DataFrame
    ) -> None:
        """
        Initialize SHAP engine.

        Parameters
        ----------
        background_data : pd.DataFrame
        """

        LOGGER.info(
            "Initializing SHAP explainer"
        )

        self.shap_explainer.initialize_explainer(
            background_data
        )

    def global_explainability(
        self,
        data: pd.DataFrame,
        feature_names: list[str]
    ) -> Dict:
        """
        Generate global explainability report.

        Parameters
        ----------
        data : pd.DataFrame

        feature_names : list[str]

        Returns
        -------
        Dict
        """

        shap_values = (
            self.shap_explainer
            .calculate_shap_values(
                data
            )
        )

        importance = (
            self.shap_explainer
            .global_feature_importance(
                shap_values,
                feature_names
            )
        )

        return (
            self.report_generator
            .generate_global_report(
                importance
            )
        )

    def athlete_explainability(
        self,
        athlete_id: int,
        athlete_data: pd.DataFrame,
        feature_names: list[str]
    ) -> Dict:
        """
        Generate athlete explanation.

        Parameters
        ----------
        athlete_id : int

        athlete_data : pd.DataFrame

        feature_names : list[str]

        Returns
        -------
        Dict
        """

        shap_values = (
            self.shap_explainer
            .calculate_shap_values(
                athlete_data
            )
        )

        explanation = (
            self.shap_explainer
            .explain_single_prediction(
                shap_values=shap_values,
                row_index=0,
                feature_names=feature_names
            )
        )

        return (
            self.report_generator
            .generate_local_report(
                athlete_id=athlete_id,
                explanation=explanation
            )
        )

    def save_global_report(
        self,
        data: pd.DataFrame,
        feature_names: list[str],
        filename: str
    ) -> str:
        """
        Generate and save global report.

        Parameters
        ----------
        data : pd.DataFrame

        feature_names : list[str]

        filename : str

        Returns
        -------
        str
        """

        report = (
            self.global_explainability(
                data,
                feature_names
            )
        )

        return (
            self.report_generator
            .save_report(
                report,
                filename
            )
        )

    def save_athlete_report(
        self,
        athlete_id: int,
        athlete_data: pd.DataFrame,
        feature_names: list[str],
        filename: str
    ) -> str:
        """
        Generate and save athlete report.

        Parameters
        ----------
        athlete_id : int

        athlete_data : pd.DataFrame

        feature_names : list[str]

        filename : str

        Returns
        -------
        str
        """

        report = (
            self.athlete_explainability(
                athlete_id,
                athlete_data,
                feature_names
            )
        )

        return (
            self.report_generator
            .save_report(
                report,
                filename
            )
        )

    def run(
        self,
        background_data: pd.DataFrame,
        data: pd.DataFrame,
        feature_names: list[str]
    ) -> Dict:
        """
        Execute complete explainability workflow.

        Parameters
        ----------
        background_data : pd.DataFrame

        data : pd.DataFrame

        feature_names : list[str]

        Returns
        -------
        Dict
        """

        self.initialize(
            background_data
        )

        global_report = (
            self.global_explainability(
                data,
                feature_names
            )
        )

        LOGGER.info(
            "Explainability pipeline completed"
        )

        return {
            "global_report":
                global_report
        }