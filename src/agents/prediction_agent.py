"""
Prediction Agent for ATHENA.

This agent is responsible for:

- Injury risk prediction
- Athlete risk assessment
- Prediction interpretation
- Database prediction storage

Used by:
- Coach Agent
- Dashboard
- Recommendation Agent
"""

from typing import Dict

import pandas as pd

from src.ml.predict import Predictor
from src.database.connection import (
    database_connection
)
from src.database.models import Prediction
from src.database.repository import (
    PredictionRepository
)
from src.utils.logger import get_logger


LOGGER = get_logger(__name__)


class PredictionAgent:
    """
    Injury prediction agent.
    """

    def __init__(
        self,
        model_name: str = "lightgbm"
    ):
        self.model_name = model_name

        self.predictor = Predictor(
            model_name=model_name
        )

    def predict_athlete_risk(
        self,
        athlete_features: pd.DataFrame
    ) -> Dict:
        """
        Predict injury risk for a single athlete.

        Parameters
        ----------
        athlete_features : pd.DataFrame

        Returns
        -------
        Dict
        """

        prediction = (
            self.predictor
            .predict_single_athlete(
                athlete_features
            )
        )

        LOGGER.info(
            "Athlete risk prediction completed"
        )

        return prediction

    def risk_category(
        self,
        risk_score: float
    ) -> str:
        """
        Convert risk score into category.

        Parameters
        ----------
        risk_score : float

        Returns
        -------
        str
        """

        if risk_score >= 0.75:
            return "HIGH"

        if risk_score >= 0.50:
            return "MEDIUM"

        return "LOW"

    def generate_prediction_report(
        self,
        athlete_id: int,
        athlete_features: pd.DataFrame
    ) -> Dict:
        """
        Generate prediction report.

        Parameters
        ----------
        athlete_id : int

        athlete_features : pd.DataFrame

        Returns
        -------
        Dict
        """

        prediction = (
            self.predict_athlete_risk(
                athlete_features
            )
        )

        risk_score = (
            prediction["risk_score"]
        )

        category = self.risk_category(
            risk_score
        )

        return {
            "athlete_id":
                athlete_id,
            "model_name":
                self.model_name,
            "risk_score":
                risk_score,
            "risk_percentage":
                prediction[
                    "risk_percentage"
                ],
            "risk_category":
                category,
            "high_risk":
                prediction[
                    "high_risk"
                ]
        }

    def save_prediction(
        self,
        athlete_id: int,
        prediction_report: Dict
    ) -> None:
        """
        Persist prediction to database.

        Parameters
        ----------
        athlete_id : int

        prediction_report : Dict
        """

        with (
            database_connection
            .session_scope()
        ) as session:

            repository = (
                PredictionRepository(
                    session
                )
            )

            prediction = Prediction(
                athlete_id=athlete_id,
                risk_score=prediction_report[
                    "risk_score"
                ],
                high_risk=prediction_report[
                    "high_risk"
                ],
                model_name=prediction_report[
                    "model_name"
                ]
            )

            repository.create(
                prediction
            )

        LOGGER.info(
            "Prediction saved for athlete %s",
            athlete_id
        )

    def predict_and_save(
        self,
        athlete_id: int,
        athlete_features: pd.DataFrame
    ) -> Dict:
        """
        Execute complete prediction workflow.

        Parameters
        ----------
        athlete_id : int

        athlete_features : pd.DataFrame

        Returns
        -------
        Dict
        """

        report = (
            self.generate_prediction_report(
                athlete_id,
                athlete_features
            )
        )

        self.save_prediction(
            athlete_id,
            report
        )

        return report