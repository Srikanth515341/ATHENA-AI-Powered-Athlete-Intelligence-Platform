"""
Data Agent for ATHENA.

This agent is responsible for retrieving athlete data,
summarizing athlete profiles, and serving as the data
access layer for other AI agents.

Used by:
- Coach Agent
- Prediction Agent
- Explainability Agent
- Recommendation Agent
"""

from typing import Any, Dict, Optional

from src.database.connection import database_connection
from src.database.repository import (
    AthleteRepository,
    InjuryRepository,
    TrainingSessionRepository,
    PredictionRepository,
    RecommendationRepository
)
from src.utils.logger import get_logger


LOGGER = get_logger(__name__)


class DataAgent:
    """
    Athlete data retrieval agent.
    """

    def get_athlete_profile(
        self,
        athlete_id: int
    ) -> Optional[Dict[str, Any]]:
        """
        Retrieve complete athlete profile.
        """

        with database_connection.session_scope() as session:

            athlete_repository = AthleteRepository(session)

            athlete = athlete_repository.get_by_id(
                athlete_id
            )

            if athlete is None:
                return None

            return {
                "athlete_id": athlete.athlete_id,
                "athlete_name": athlete.athlete_name,
                "age": athlete.age,
                "sport": athlete.sport,
                "position": athlete.position
            }

    def get_injury_history(
        self,
        athlete_id: int
    ) -> Dict:
        """
        Retrieve athlete injury history.
        """

        with database_connection.session_scope() as session:

            repository = InjuryRepository(session)

            injuries = repository.get_by_athlete(
                athlete_id
            )

            return {
                "injury_count": len(injuries),
                "injuries": [
                    {
                        "injury_type": injury.injury_type,
                        "injury_date": str(
                            injury.injury_date
                        ),
                        "recovery_days": injury.recovery_days
                    }
                    for injury in injuries
                ]
            }

    def get_training_history(
        self,
        athlete_id: int
    ) -> Dict:
        """
        Retrieve training history.
        """

        with database_connection.session_scope() as session:

            repository = TrainingSessionRepository(
                session
            )

            sessions = repository.get_recent_sessions(
                athlete_id=athlete_id,
                limit=30
            )

            return {
                "session_count": len(sessions),
                "sessions": [
                    {
                        "session_date": str(
                            item.session_date
                        ),
                        "workload": item.workload,
                        "recovery_score": item.recovery_score,
                        "fatigue_score": item.fatigue_score,
                        "sleep_hours": item.sleep_hours
                    }
                    for item in sessions
                ]
            }

    def get_latest_prediction(
        self,
        athlete_id: int
    ) -> Optional[Dict[str, Any]]:
        """
        Retrieve latest prediction.
        """

        with database_connection.session_scope() as session:

            repository = PredictionRepository(
                session
            )

            prediction = repository.latest_prediction(
                athlete_id
            )

            if prediction is None:
                return None

            return {
                "risk_score": prediction.risk_score,
                "high_risk": prediction.high_risk,
                "model_name": prediction.model_name,
                "created_at": str(
                    prediction.created_at
                )
            }

    def get_latest_recommendation(
        self,
        athlete_id: int
    ) -> Optional[Dict[str, Any]]:
        """
        Retrieve latest recommendation.
        """

        with database_connection.session_scope() as session:

            repository = RecommendationRepository(
                session
            )

            recommendation = (
                repository.latest_recommendation(
                    athlete_id
                )
            )

            if recommendation is None:
                return None

            return {
                "recommendation": (
                    recommendation.recommendation_text
                ),
                "created_at": str(
                    recommendation.created_at
                )
            }

    def athlete_dashboard_snapshot(
        self,
        athlete_id: int
    ) -> Dict:
        """
        Generate dashboard-ready athlete snapshot.
        """

        LOGGER.info(
            "Preparing athlete snapshot: %s",
            athlete_id
        )

        return {
            "profile": self.get_athlete_profile(
                athlete_id
            ),
            "injuries": self.get_injury_history(
                athlete_id
            ),
            "training": self.get_training_history(
                athlete_id
            ),
            "prediction": self.get_latest_prediction(
                athlete_id
            ),
            "recommendation": self.get_latest_recommendation(
                athlete_id
            )
        }