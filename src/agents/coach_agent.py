"""
Coach Agent for ATHENA.

This is the primary orchestration agent that combines:

- Athlete Data
- Injury Predictions
- Explainability
- Recommendations

and provides a coach-friendly summary.

Used by:
- Dashboard
- Coach Assistant Page
- Agent Pipeline
"""

from typing import Dict

from src.agents.data_agent import (
    DataAgent
)
from src.agents.prediction_agent import (
    PredictionAgent
)
from src.agents.recommendation_agent import (
    RecommendationAgent
)
from src.utils.logger import get_logger


LOGGER = get_logger(__name__)


class CoachAgent:
    """
    Main coaching intelligence agent.
    """

    def __init__(
        self,
        model_name: str = "lightgbm"
    ):
        self.data_agent = DataAgent()

        self.prediction_agent = (
            PredictionAgent(
                model_name=model_name
            )
        )

        self.recommendation_agent = (
            RecommendationAgent()
        )

    def generate_coach_summary(
        self,
        athlete_id: int,
        athlete_features,
        top_risk_factors: Dict[str, float]
    ) -> Dict:
        """
        Generate complete coach summary.

        Parameters
        ----------
        athlete_id : int

        athlete_features : pd.DataFrame

        top_risk_factors : Dict[str, float]

        Returns
        -------
        Dict
        """

        athlete_profile = (
            self.data_agent
            .get_athlete_profile(
                athlete_id
            )
        )

        prediction_report = (
            self.prediction_agent
            .generate_prediction_report(
                athlete_id,
                athlete_features
            )
        )

        recommendation_report = (
            self.recommendation_agent
            .create_report(
                athlete_id=athlete_id,
                risk_score=prediction_report[
                    "risk_score"
                ],
                top_risk_factors=(
                    top_risk_factors
                )
            )
        )

        return {
            "athlete":
                athlete_profile,
            "prediction":
                prediction_report,
            "recommendations":
                recommendation_report[
                    "recommendations"
                ]
        }

    def athlete_status(
        self,
        risk_score: float
    ) -> str:
        """
        Convert injury risk score
        into coach-friendly status.

        Parameters
        ----------
        risk_score : float

        Returns
        -------
        str
        """

        if risk_score >= 0.75:
            return "High Risk"

        if risk_score >= 0.50:
            return "Moderate Risk"

        return "Low Risk"

    def generate_coach_message(
        self,
        athlete_name: str,
        risk_score: float
    ) -> str:
        """
        Generate natural language
        coaching summary.

        Parameters
        ----------
        athlete_name : str

        risk_score : float

        Returns
        -------
        str
        """

        status = (
            self.athlete_status(
                risk_score
            )
        )

        return (
            f"Athlete {athlete_name} "
            f"is currently classified as "
            f"{status}. "
            f"Current injury risk score "
            f"is {risk_score:.2%}."
        )

    def generate_complete_report(
        self,
        athlete_id: int,
        athlete_features,
        top_risk_factors: Dict[str, float]
    ) -> Dict:
        """
        Generate full coach report.

        Parameters
        ----------
        athlete_id : int

        athlete_features : pd.DataFrame

        top_risk_factors : Dict[str, float]

        Returns
        -------
        Dict
        """

        report = (
            self.generate_coach_summary(
                athlete_id,
                athlete_features,
                top_risk_factors
            )
        )

        athlete_name = (
            report["athlete"]
            .get(
                "athlete_name",
                "Unknown Athlete"
            )
            if report["athlete"]
            else "Unknown Athlete"
        )

        risk_score = (
            report["prediction"]
            ["risk_score"]
        )

        report["coach_message"] = (
            self.generate_coach_message(
                athlete_name,
                risk_score
            )
        )

        LOGGER.info(
            "Coach report generated "
            "for athlete %s",
            athlete_id
        )

        return report

    def save_recommendations(
        self,
        athlete_id: int,
        risk_score: float,
        top_risk_factors: Dict[str, float]
    ) -> None:
        """
        Persist recommendation report.

        Parameters
        ----------
        athlete_id : int

        risk_score : float

        top_risk_factors : Dict[str, float]
        """

        self.recommendation_agent.generate_and_save(
            athlete_id=athlete_id,
            risk_score=risk_score,
            top_risk_factors=top_risk_factors
        )