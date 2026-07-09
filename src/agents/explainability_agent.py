"""
Explainability Agent for ATHENA.

This agent is responsible for:

- SHAP-based explanations
- Global feature importance
- Local athlete explanations
- Explainability report generation

Used by:
- Coach Agent
- Dashboard
- Recommendation Agent
"""

from typing import Dict

import pandas as pd

from src.explainability.shap_explainer import (
    SHAPExplainer
)
from src.explainability.report_generator import (
    ExplainabilityReportGenerator
)
from src.utils.logger import get_logger


LOGGER = get_logger(__name__)


class ExplainabilityAgent:
    """
    Explainability orchestration agent.
    """

    def __init__(
        self,
        model,
        background_data: pd.DataFrame
    ):
        self.model = model

        self.shap_explainer = SHAPExplainer(
            model=model
        )

        self.shap_explainer.initialize_explainer(
            background_data
        )

        self.report_generator = (
            ExplainabilityReportGenerator()
        )

    def global_explanation(
        self,
        data: pd.DataFrame,
        feature_names: list[str]
    ) -> Dict:
        """
        Generate global model explanation.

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
            .calculate_shap_values(data)
        )

        report = (
            self.report_generator
            .generate_global_report(
                self.shap_explainer
                .global_feature_importance(
                    shap_values,
                    feature_names
                )
            )
        )

        LOGGER.info(
            "Global explainability report generated"
        )

        return report

    def athlete_explanation(
        self,
        athlete_id: int,
        athlete_data: pd.DataFrame,
        feature_names: list[str]
    ) -> Dict:
        """
        Generate athlete-specific explanation.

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

        report = (
            self.report_generator
            .generate_local_report(
                athlete_id=athlete_id,
                explanation=explanation
            )
        )

        LOGGER.info(
            "Local explainability report generated "
            "for athlete %s",
            athlete_id
        )

        return report

    def top_risk_factors(
        self,
        athlete_data: pd.DataFrame,
        feature_names: list[str],
        top_n: int = 5
    ) -> Dict:
        """
        Retrieve top risk-driving features.

        Parameters
        ----------
        athlete_data : pd.DataFrame

        feature_names : list[str]

        top_n : int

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

        return dict(
            list(
                explanation.items()
            )[:top_n]
        )

    def generate_summary(
        self,
        athlete_id: int,
        athlete_data: pd.DataFrame,
        feature_names: list[str],
        risk_score: float
    ) -> Dict:
        """
        Generate explainability summary.

        Parameters
        ----------
        athlete_id : int

        athlete_data : pd.DataFrame

        feature_names : list[str]

        risk_score : float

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

        feature_importance = (
            self.shap_explainer
            .explain_single_prediction(
                shap_values,
                0,
                feature_names
            )
        )

        return (
            self.report_generator
            .generate_summary_report(
                athlete_id=athlete_id,
                risk_score=risk_score,
                feature_importance=feature_importance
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
            self.athlete_explanation(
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