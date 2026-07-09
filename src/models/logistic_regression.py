"""
Logistic Regression Model for ATHENA.

This module provides a standardized wrapper around
Scikit-Learn Logistic Regression for injury prediction.

Used by:
- Training Pipeline
- Prediction Pipeline
- Benchmarking
"""

from typing import Dict

import numpy as np

from sklearn.linear_model import LogisticRegression

from src.utils.metrics import MetricsEvaluator


class LogisticRegressionModel:
    """
    Logistic Regression classifier wrapper.
    """

    def __init__(
        self,
        random_state: int = 42
    ):
        self.model = LogisticRegression(
            random_state=random_state,
            max_iter=1000,
            class_weight="balanced"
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
        Generate class probabilities.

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
        Evaluate model performance.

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
        Return coefficient-based
        feature importance.

        Parameters
        ----------
        feature_names : list

        Returns
        -------
        Dict[str, float]
        """

        coefficients = (
            self.model.coef_[0]
        )

        return {
            feature: float(weight)
            for feature, weight in zip(
                feature_names,
                coefficients
            )
        }

    def get_model(self):
        """
        Return underlying model.

        Returns
        -------
        LogisticRegression
        """

        return self.model