"""
Recommendation Agent for ATHENA.

This agent generates actionable recommendations for
coaches and athletes using:

- Risk Predictions
- SHAP Explanations
- Counterfactual Analysis

Used by:
- Coach Agent
- Dashboard
- Recommendation Reports
"""

from typing import Dict
from typing import List

from src.database.connection import (
    database_connection
)
from src.database.models import (
    Recommendation
)
from src.database.repository import (
    RecommendationRepository
)
from src.utils.logger import get_logger


LOGGER = get_logger(__name__)


class RecommendationAgent:
    """
    Athlete recommendation agent.
    """

    def __init__(self):
        pass

    @staticmethod
    def generate_recommendations(
        risk_score: float,
        top_risk_factors: Dict[str, float]
    ) -> List[str]:
        """
        Generate recommendations based on
        risk score and SHAP features.

        Parameters
        ----------
        risk_score : float

        top_risk_factors : Dict[str, float]

        Returns
        -------
        List[str]
        """

        recommendations = []

        if risk_score >= 0.75:

            recommendations.append(
                "Reduce training workload immediately."
            )

            recommendations.append(
                "Increase athlete recovery monitoring."
            )

            recommendations.append(
                "Review medical and wellness data."
            )

        elif risk_score >= 0.50:

            recommendations.append(
                "Monitor workload progression closely."
            )

            recommendations.append(
                "Optimize sleep and recovery routines."
            )

        else:

            recommendations.append(
                "Maintain current training plan."
            )

        for feature in list(
            top_risk_factors.keys()
        )[:5]:

            feature_name = (
                feature.replace(
                    "_",
                    " "
                ).title()
            )

            recommendations.append(
                f"Review athlete {feature_name}."
            )

        return recommendations

    def create_report(
        self,
        athlete_id: int,
        risk_score: float,
        top_risk_factors: Dict[str, float]
    ) -> Dict:
        """
        Generate structured recommendation report.

        Parameters
        ----------
        athlete_id : int

        risk_score : float

        top_risk_factors : Dict[str, float]

        Returns
        -------
        Dict
        """

        recommendations = (
            self.generate_recommendations(
                risk_score,
                top_risk_factors
            )
        )

        return {
            "athlete_id": athlete_id,
            "risk_score": risk_score,
            "recommendations": recommendations
        }

    def save_recommendation(
        self,
        athlete_id: int,
        recommendation_text: str
    ) -> None:
        """
        Save recommendation in database.

        Parameters
        ----------
        athlete_id : int

        recommendation_text : str
        """

        with (
            database_connection
            .session_scope()
        ) as session:

            repository = (
                RecommendationRepository(
                    session
                )
            )

            recommendation = Recommendation(
                athlete_id=athlete_id,
                recommendation_text=(
                    recommendation_text
                )
            )

            repository.create(
                recommendation
            )

        LOGGER.info(
            "Recommendation saved for athlete %s",
            athlete_id
        )

    def generate_and_save(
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

        report = self.create_report(
            athlete_id=athlete_id,
            risk_score=risk_score,
            top_risk_factors=top_risk_factors
        )

        recommendation_text = "\n".join(
            report["recommendations"]
        )

        self.save_recommendation(
            athlete_id,
            recommendation_text
        )

        return report