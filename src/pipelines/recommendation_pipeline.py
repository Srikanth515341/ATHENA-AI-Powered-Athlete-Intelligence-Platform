"""
Recommendation Pipeline for ATHENA.

This pipeline executes the recommendation workflow:

1. Generate Injury Risk Prediction
2. Generate Explainability Insights
3. Identify Top Risk Factors
4. Generate Recommendations
5. Store Recommendations
6. Generate Recommendation Report

Used by:
- Dashboard
- Coach Assistant
- Recommendation Center
"""

from typing import Dict

import pandas as pd

from src.agents.recommendation_agent import (
    RecommendationAgent
)
from src.agents.prediction_agent import (
    PredictionAgent
)
from src.utils.logger import (
    get_logger
)


LOGGER = get_logger(__name__)


class RecommendationPipeline:
    """
    ATHENA recommendation pipeline.
    """

    def __init__(
        self,
        model_name: str = "lightgbm"
    ):
        self.model_name = model_name

        self.prediction_agent = (
            PredictionAgent(
                model_name=model_name
            )
        )

        self.recommendation_agent = (
            RecommendationAgent()
        )

    def build_recommendations(
        self,
        athlete_id: int,
        athlete_features: pd.DataFrame,
        top_risk_factors: Dict[str, float]
    ) -> Dict:
        """
        Generate recommendations.

        Parameters
        ----------
        athlete_id : int

        athlete_features : pd.DataFrame

        top_risk_factors : Dict[str, float]

        Returns
        -------
        Dict
        """

        prediction_report = (
            self.prediction_agent
            .generate_prediction_report(
                athlete_id=athlete_id,
                athlete_features=athlete_features
            )
        )

        risk_score = (
            prediction_report["risk_score"]
        )

        recommendation_report = (
            self.recommendation_agent
            .create_report(
                athlete_id=athlete_id,
                risk_score=risk_score,
                top_risk_factors=top_risk_factors
            )
        )

        return {
            "athlete_id":
                athlete_id,
            "prediction":
                prediction_report,
            "recommendation":
                recommendation_report
        }

    def save_recommendations(
        self,
        athlete_id: int,
        risk_score: float,
        top_risk_factors: Dict[str, float]
    ) -> Dict:
        """
        Generate and persist recommendations.

        Parameters
        ----------
        athlete_id : int

        risk_score : float

        top_risk_factors : Dict[str, float]

        Returns
        -------
        Dict
        """

        return (
            self.recommendation_agent
            .generate_and_save(
                athlete_id=athlete_id,
                risk_score=risk_score,
                top_risk_factors=top_risk_factors
            )
        )

    def run(
        self,
        athlete_id: int,
        athlete_features: pd.DataFrame,
        top_risk_factors: Dict[str, float]
    ) -> Dict:
        """
        Execute recommendation workflow.

        Parameters
        ----------
        athlete_id : int

        athlete_features : pd.DataFrame

        top_risk_factors : Dict[str, float]

        Returns
        -------
        Dict
        """

        LOGGER.info(
            "Starting recommendation pipeline"
        )

        report = (
            self.build_recommendations(
                athlete_id=athlete_id,
                athlete_features=athlete_features,
                top_risk_factors=top_risk_factors
            )
        )

        risk_score = (
            report["prediction"]["risk_score"]
        )

        self.save_recommendations(
            athlete_id=athlete_id,
            risk_score=risk_score,
            top_risk_factors=top_risk_factors
        )

        LOGGER.info(
            "Recommendation pipeline completed"
        )

        return report