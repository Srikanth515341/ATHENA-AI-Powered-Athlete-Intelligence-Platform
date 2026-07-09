"""
Database query services for ATHENA.

This module contains reusable analytical queries used by:

- Dashboard
- Agents
- Prediction Pipeline
- Explainability Pipeline
- Reporting

All database-specific business queries should be
implemented here rather than inside repositories.
"""

from sqlalchemy import func

from src.database.models import Athlete
from src.database.models import Injury
from src.database.models import Prediction
from src.database.models import Recommendation
from src.database.models import TrainingSession


class AnalyticsQueries:
    """
    ATHENA analytical database queries.
    """

    def __init__(self, session):
        self.session = session

    def total_athletes(self) -> int:
        """
        Get total athletes.

        Returns
        -------
        int
        """

        return (
            self.session.query(Athlete)
            .count()
        )

    def total_injuries(self) -> int:
        """
        Get total injury records.

        Returns
        -------
        int
        """

        return (
            self.session.query(Injury)
            .count()
        )

    def total_predictions(self) -> int:
        """
        Get total predictions.

        Returns
        -------
        int
        """

        return (
            self.session.query(Prediction)
            .count()
        )

    def high_risk_athletes(self):
        """
        Retrieve athletes classified
        as high risk.

        Returns
        -------
        list
        """

        return (
            self.session.query(Prediction)
            .filter(
                Prediction.high_risk.is_(True)
            )
            .all()
        )

    def average_risk_score(self) -> float:
        """
        Calculate average injury risk.

        Returns
        -------
        float
        """

        value = (
            self.session.query(
                func.avg(
                    Prediction.risk_score
                )
            )
            .scalar()
        )

        return float(value) if value else 0.0

    def athlete_training_history(
        self,
        athlete_id: int
    ):
        """
        Retrieve athlete training history.

        Parameters
        ----------
        athlete_id : int

        Returns
        -------
        list
        """

        return (
            self.session.query(
                TrainingSession
            )
            .filter(
                TrainingSession.athlete_id
                == athlete_id
            )
            .order_by(
                TrainingSession.session_date
            )
            .all()
        )

    def athlete_injury_history(
        self,
        athlete_id: int
    ):
        """
        Retrieve injury history.

        Parameters
        ----------
        athlete_id : int

        Returns
        -------
        list
        """

        return (
            self.session.query(
                Injury
            )
            .filter(
                Injury.athlete_id
                == athlete_id
            )
            .order_by(
                Injury.injury_date.desc()
            )
            .all()
        )

    def athlete_latest_prediction(
        self,
        athlete_id: int
    ):
        """
        Retrieve most recent prediction.

        Parameters
        ----------
        athlete_id : int

        Returns
        -------
        Prediction | None
        """

        return (
            self.session.query(
                Prediction
            )
            .filter(
                Prediction.athlete_id
                == athlete_id
            )
            .order_by(
                Prediction.created_at.desc()
            )
            .first()
        )

    def athlete_latest_recommendation(
        self,
        athlete_id: int
    ):
        """
        Retrieve latest recommendation.

        Parameters
        ----------
        athlete_id : int

        Returns
        -------
        Recommendation | None
        """

        return (
            self.session.query(
                Recommendation
            )
            .filter(
                Recommendation.athlete_id
                == athlete_id
            )
            .order_by(
                Recommendation.created_at.desc()
            )
            .first()
        )

    def injury_distribution(self):
        """
        Injury type distribution.

        Returns
        -------
        list
        """

        return (
            self.session.query(
                Injury.injury_type,
                func.count(
                    Injury.injury_type
                ).label("count")
            )
            .group_by(
                Injury.injury_type
            )
            .all()
        )

    def sport_distribution(self):
        """
        Athlete distribution by sport.

        Returns
        -------
        list
        """

        return (
            self.session.query(
                Athlete.sport,
                func.count(
                    Athlete.athlete_id
                ).label("count")
            )
            .group_by(
                Athlete.sport
            )
            .all()
        )