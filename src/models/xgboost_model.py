"""
XGBoost Model for ATHENA.

This module provides a standardized wrapper around
XGBoost for injury risk prediction.

Used by:
- Training Pipeline
- Prediction Pipeline
- Benchmarking
"""

from typing import Dict

import numpy as np

from xgboost import XGBClassifier

from src.utils.metrics import MetricsEvaluator


class XGBoostModel:
    """
    XGBoost classifier wrapper.
    """

    def __init__(
        self,
        random_state: int = 42
    ):
        self.model = XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="binary:logistic",
            eval_metric="logloss",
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
            Test dataset.

        y_test
            Ground truth labels.

        Returns
        -------
        Dict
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
        Return underlying XGBoost model.

        Returns
        -------
        XGBClassifier
        """

        return self.model