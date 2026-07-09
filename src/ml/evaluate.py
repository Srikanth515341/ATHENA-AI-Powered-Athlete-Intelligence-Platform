"""
Model Evaluation Module for ATHENA.

This module evaluates trained machine learning models
and generates standardized performance reports.

Supported Metrics
-----------------
- Accuracy
- Precision
- Recall
- F1 Score
- ROC AUC
- Confusion Matrix

Used by:
- Training Pipeline
- Benchmarking
- Reporting
"""

from typing import Dict

from src.utils.logger import get_logger
from src.utils.metrics import MetricsEvaluator


LOGGER = get_logger(__name__)


class ModelEvaluator:
    """
    ATHENA model evaluation service.
    """

    @staticmethod
    def evaluate_model(
        model,
        x_test,
        y_test
    ) -> Dict:
        """
        Evaluate a trained model.

        Parameters
        ----------
        model : object
            Trained model wrapper.

        x_test
            Test features.

        y_test
            Ground truth labels.

        Returns
        -------
        Dict
            Evaluation report.
        """

        LOGGER.info(
            "Starting model evaluation"
        )

        evaluation_report = model.evaluate(
            x_test=x_test,
            y_test=y_test
        )

        LOGGER.info(
            "Model evaluation completed"
        )

        return evaluation_report

    @staticmethod
    def compare_models(
        trained_models: Dict,
        x_test,
        y_test
    ) -> Dict:
        """
        Compare multiple models.

        Parameters
        ----------
        trained_models : Dict

        x_test

        y_test

        Returns
        -------
        Dict
        """

        results = {}

        for (
            model_name,
            model
        ) in trained_models.items():

            LOGGER.info(
                "Evaluating %s",
                model_name
            )

            results[
                model_name
            ] = model.evaluate(
                x_test=x_test,
                y_test=y_test
            )

        return results

    @staticmethod
    def best_model(
        evaluation_results: Dict,
        metric: str = "roc_auc"
    ) -> Dict:
        """
        Identify best performing model.

        Parameters
        ----------
        evaluation_results : Dict

        metric : str

        Returns
        -------
        Dict
        """

        best_name = None
        best_score = float("-inf")

        for (
            model_name,
            result
        ) in evaluation_results.items():

            score = result["metrics"][
                metric
            ]

            if score > best_score:
                best_score = score
                best_name = model_name

        return {
            "model_name": best_name,
            "score": best_score,
            "metric": metric
        }

    @staticmethod
    def evaluate_predictions(
        y_true,
        y_pred,
        y_proba
    ) -> Dict:
        """
        Evaluate raw prediction outputs.

        Parameters
        ----------
        y_true

        y_pred

        y_proba

        Returns
        -------
        Dict
        """

        return MetricsEvaluator.evaluate(
            y_true=y_true,
            y_pred=y_pred,
            y_proba=y_proba
        )