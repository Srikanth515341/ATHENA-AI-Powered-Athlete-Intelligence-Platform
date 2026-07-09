"""
Repository Layer for ATHENA.

This module provides database access abstractions for:

- Athletes
- Injuries
- Training Sessions
- Predictions
- Recommendations

Used by:
- Agents
- Dashboard
- Pipelines
"""

from sqlalchemy import desc

from src.database.models import (
    Athlete,
    Injury,
    Prediction,
    Recommendation,
    TrainingSession
)


class BaseRepository:
    """
    Base repository.
    """

    def __init__(self, session):
        self.session = session

    def create(
        self,
        entity
    ):
        """
        Create entity.
        """

        self.session.add(entity)

        self.session.flush()

        return entity

    def delete(
        self,
        entity
    ) -> None:
        """
        Delete entity.
        """

        self.session.delete(entity)

    def save(self):
        """
        Flush session.
        """

        self.session.flush()


class AthleteRepository(
    BaseRepository
):
    """
    Athlete repository.
    """

    def get_by_id(
        self,
        athlete_id: int
    ):
        return (
            self.session.query(
                Athlete
            )
            .filter(
                Athlete.athlete_id
                == athlete_id
            )
            .first()
        )

    def get_all(self):
        return (
            self.session.query(
                Athlete
            )
            .all()
        )


class InjuryRepository(
    BaseRepository
):
    """
    Injury repository.
    """

    def get_by_athlete(
        self,
        athlete_id: int
    ):
        return (
            self.session.query(
                Injury
            )
            .filter(
                Injury.athlete_id
                == athlete_id
            )
            .order_by(
                desc(
                    Injury.injury_date
                )
            )
            .all()
        )


class TrainingSessionRepository(
    BaseRepository
):
    """
    Training session repository.
    """

    def get_by_athlete(
        self,
        athlete_id: int
    ):
        return (
            self.session.query(
                TrainingSession
            )
            .filter(
                TrainingSession.athlete_id
                == athlete_id
            )
            .all()
        )

    def get_recent_sessions(
        self,
        athlete_id: int,
        limit: int = 30
    ):
        return (
            self.session.query(
                TrainingSession
            )
            .filter(
                TrainingSession.athlete_id
                == athlete_id
            )
            .order_by(
                desc(
                    TrainingSession.session_date
                )
            )
            .limit(limit)
            .all()
        )


class PredictionRepository(
    BaseRepository
):
    """
    Prediction repository.
    """

    def get_by_athlete(
        self,
        athlete_id: int
    ):
        return (
            self.session.query(
                Prediction
            )
            .filter(
                Prediction.athlete_id
                == athlete_id
            )
            .all()
        )

    def latest_prediction(
        self,
        athlete_id: int
    ):
        return (
            self.session.query(
                Prediction
            )
            .filter(
                Prediction.athlete_id
                == athlete_id
            )
            .order_by(
                desc(
                    Prediction.created_at
                )
            )
            .first()
        )


class RecommendationRepository(
    BaseRepository
):
    """
    Recommendation repository.
    """

    def get_by_athlete(
        self,
        athlete_id: int
    ):
        return (
            self.session.query(
                Recommendation
            )
            .filter(
                Recommendation.athlete_id
                == athlete_id
            )
            .all()
        )

    def latest_recommendation(
        self,
        athlete_id: int
    ):
        return (
            self.session.query(
                Recommendation
            )
            .filter(
                Recommendation.athlete_id
                == athlete_id
            )
            .order_by(
                desc(
                    Recommendation.created_at
                )
            )
            .first()
        )