"""
Prediction Module for ATHENA.

This module is responsible for:

- Loading trained models
- Generating injury risk predictions
- Producing prediction probabilities
- Creating prediction reports

Used by:
- Prediction Pipeline
- Dashboard
- Agents
"""

from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

from src.utils.helpers import load_pickle
from src.utils.logger import get_logger


LOGGER = get_logger(__name__)


class HeuristicRiskModel:
    """
    Lightweight fallback predictor used when a trained model artifact is missing.
    """

    def predict(self, features: pd.DataFrame):
        probabilities = self.predict_proba(features)
        return (probabilities[:, 1] >= 0.5).astype(int)

    def predict_proba(self, features: pd.DataFrame):
        scores = []

        for _, row in features.iterrows():
            workload = float(row.get("workload", 0.0))
            recovery = float(row.get("recovery_score", 0.0))
            fatigue = float(row.get("fatigue_score", 0.0))
            sleep = float(row.get("sleep_hours", 0.0))
            stress = float(row.get("stress_score", 0.0))
            soreness = float(row.get("soreness_score", 0.0))

            risk_score = (
                0.25 * min(workload / 200.0, 1.0)
                + 0.25 * max(1 - recovery / 100.0, 0.0)
                + 0.20 * fatigue / 100.0
                + 0.10 * max(1 - sleep / 10.0, 0.0)
                + 0.10 * stress / 100.0
                + 0.10 * soreness / 100.0
            )

            scores.append(float(np.clip(risk_score, 0.0, 1.0)))

        scores_array = np.array(scores, dtype=float)
        return np.column_stack([1 - scores_array, scores_array])


class Predictor:
    """
    ATHENA prediction service.
    """

    MODEL_DIRECTORY = (
        Path(__file__).resolve().parents[2]
        / "models_artifacts"
        / "trained_models"
    )

    def __init__(
        self,
        model_name: str
    ):
        self.model_name = model_name
        self.model = self.load_model()

    def load_model(self):
        """
        Load trained model.

        Returns
        -------
        object
            Trained model wrapper.
        """

        model_path = (
            self.MODEL_DIRECTORY
            /
            f"{self.model_name}.pkl"
        )

        if not model_path.exists():
            LOGGER.warning(
                "Model artifact not found at %s; using heuristic fallback predictor",
                model_path,
            )
            return HeuristicRiskModel()

        LOGGER.info(
            "Loading model: %s",
            model_path
        )

        return load_pickle(model_path)

    def predict(
        self,
        features: pd.DataFrame
    ):
        """
        Generate class predictions.

        Parameters
        ----------
        features : pd.DataFrame

        Returns
        -------
        numpy.ndarray
        """

        LOGGER.info(
            "Generating predictions"
        )

        return self.model.predict(
            features
        )

    def predict_probability(
        self,
        features: pd.DataFrame
    ):
        """
        Generate prediction probabilities.

        Parameters
        ----------
        features : pd.DataFrame

        Returns
        -------
        numpy.ndarray
        """

        LOGGER.info(
            "Generating prediction probabilities"
        )

        probabilities = (
            self.model.predict_proba(
                features
            )
        )

        return probabilities[:, 1]

    def predict_risk(
        self,
        features: pd.DataFrame
    ) -> Dict:
        """
        Generate structured injury risk output.

        Parameters
        ----------
        features : pd.DataFrame

        Returns
        -------
        Dict
        """

        predictions = self.predict(
            features
        )

        probabilities = (
            self.predict_probability(
                features
            )
        )

        return {
            "predictions": predictions.tolist(),
            "risk_scores": probabilities.tolist()
        }

    def predict_single_athlete(
        self,
        athlete_features: pd.DataFrame
    ) -> Dict:
        """
        Predict injury risk for one athlete.

        Parameters
        ----------
        athlete_features : pd.DataFrame

        Returns
        -------
        Dict
        """

        prediction = int(
            self.predict(
                athlete_features
            )[0]
        )

        probability = float(
            self.predict_probability(
                athlete_features
            )[0]
        )

        return {
            "high_risk": bool(
                prediction
            ),
            "risk_score": round(
                probability,
                4
            ),
            "risk_percentage": round(
                probability * 100,
                2
            )
        }