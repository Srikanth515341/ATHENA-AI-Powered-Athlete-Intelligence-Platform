"""
Database Models for ATHENA.

This module defines SQLAlchemy ORM models used by:

- Athlete Management
- Training Sessions
- Injury Records
- Predictions
- Recommendations

Used by:
- Repository Layer
- Dashboard
- Agents
"""

from datetime import datetime

from sqlalchemy import (
    Boolean,
    Column,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text
)
from sqlalchemy.orm import (
    declarative_base,
    relationship
)


Base = declarative_base()


class Athlete(Base):
    """
    Athlete master table.
    """

    __tablename__ = "athletes"

    athlete_id = Column(
        Integer,
        primary_key=True,
        autoincrement=True
    )

    athlete_name = Column(
        String(255),
        nullable=False
    )

    age = Column(
        Integer,
        nullable=False
    )

    sport = Column(
        String(100),
        nullable=False
    )

    position = Column(
        String(100),
        nullable=True
    )

    created_at = Column(
        DateTime,
        default=datetime.utcnow
    )

    injuries = relationship(
        "Injury",
        back_populates="athlete"
    )

    training_sessions = relationship(
        "TrainingSession",
        back_populates="athlete"
    )

    predictions = relationship(
        "Prediction",
        back_populates="athlete"
    )

    recommendations = relationship(
        "Recommendation",
        back_populates="athlete"
    )


class Injury(Base):
    """
    Injury history table.
    """

    __tablename__ = "injuries"

    injury_id = Column(
        Integer,
        primary_key=True,
        autoincrement=True
    )

    athlete_id = Column(
        Integer,
        ForeignKey(
            "athletes.athlete_id"
        ),
        nullable=False
    )

    injury_type = Column(
        String(255),
        nullable=False
    )

    injury_date = Column(
        Date,
        nullable=False
    )

    recovery_days = Column(
        Integer,
        nullable=True
    )

    severity = Column(
        String(50),
        nullable=True
    )

    athlete = relationship(
        "Athlete",
        back_populates="injuries"
    )


class TrainingSession(Base):
    """
    Training session table.
    """

    __tablename__ = "training_sessions"

    session_id = Column(
        Integer,
        primary_key=True,
        autoincrement=True
    )

    athlete_id = Column(
        Integer,
        ForeignKey(
            "athletes.athlete_id"
        ),
        nullable=False
    )

    session_date = Column(
        Date,
        nullable=False
    )

    workload = Column(
        Float,
        nullable=False
    )

    recovery_score = Column(
        Float,
        nullable=True
    )

    fatigue_score = Column(
        Float,
        nullable=True
    )

    sleep_hours = Column(
        Float,
        nullable=True
    )

    athlete = relationship(
        "Athlete",
        back_populates="training_sessions"
    )


class Prediction(Base):
    """
    Injury prediction table.
    """

    __tablename__ = "predictions"

    prediction_id = Column(
        Integer,
        primary_key=True,
        autoincrement=True
    )

    athlete_id = Column(
        Integer,
        ForeignKey(
            "athletes.athlete_id"
        ),
        nullable=False
    )

    risk_score = Column(
        Float,
        nullable=False
    )

    high_risk = Column(
        Boolean,
        nullable=False
    )

    model_name = Column(
        String(100),
        nullable=False
    )

    created_at = Column(
        DateTime,
        default=datetime.utcnow
    )

    athlete = relationship(
        "Athlete",
        back_populates="predictions"
    )


class Recommendation(Base):
    """
    Recommendation table.
    """

    __tablename__ = "recommendations"

    recommendation_id = Column(
        Integer,
        primary_key=True,
        autoincrement=True
    )

    athlete_id = Column(
        Integer,
        ForeignKey(
            "athletes.athlete_id"
        ),
        nullable=False
    )

    recommendation_text = Column(
        Text,
        nullable=False
    )

    created_at = Column(
        DateTime,
        default=datetime.utcnow
    )

    athlete = relationship(
        "Athlete",
        back_populates="recommendations"
    )