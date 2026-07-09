"""
Random Forest Model for ATHENA.

This module provides a standardized wrapper around
Scikit-Learn Random Forest for injury prediction.

Used by:
- Training Pipeline
- Prediction Pipeline
- Benchmarking
"""

from typing import Dict

import numpy as np

from sklearn.ensemble import RandomForestClassifier

from src.utils.metrics import MetricsEvaluator


class RandomForestModel:
    """
    Random Forest classifier wrapper.
    """

    def __init__(
        self,
        random_state: int = 42
    ):
        self.model = RandomForestClassifier(
            n_estimators=300,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1
        )

    def train(
        self,
        x_train,
        y_train
    ) -> None:
        """
        Train model.

        Parameters
        ----------
        x_train
            Training features.

        y_train
            Training labels.
        """

        self.model.fit(
            x_train,
            y_train
        )

    def predict(
        self,
        x
    ) -> np.ndarray:
        """
        Generate predictions.

        Parameters
        ----------
        x
            Input features.

        Returns
        -------
        np.ndarray
        """

        return self.model.predict(x)

    def predict_proba(
        self,
        x
    ) -> np.ndarray:
        """
        Generate prediction probabilities.

        Parameters
        ----------
        x
            Input features.

        Returns
        -------
        np.ndarray
        """

        return self.model.predict_proba(x)

    def evaluate(
        self,
        x_test,
        y_test
    ) -> Dict:
        """
        Evaluate model.

        Parameters
        ----------
        x_test
            Test features.

        y_test
            Test labels.

        Returns
        -------
        Dict
            Evaluation report.
        """

        y_pred = self.predict(
            x_test
        )

        y_proba = self.predict_proba(
            x_test
        )[:, 1]

        return MetricsEvaluator.evaluate(
            y_true=y_test,
            y_pred=y_pred,
            y_proba=y_proba
        )

    def feature_importance(
        self,
        feature_names
    ) -> Dict[str, float]:
        """
        Return feature importances.

        Parameters
        ----------
        feature_names : list

        Returns
        -------
        Dict[str, float]
        """

        importances = (
            self.model.feature_importances_
        )

        return {
            feature: float(score)
            for feature, score in zip(
                feature_names,
                importances
            )
        }

    def get_model(self):
        """
        Return underlying model.

        Returns
        -------
        RandomForestClassifier
        """

        return self.model