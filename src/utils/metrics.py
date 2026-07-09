"""
Evaluation Metrics for ATHENA.

This module provides standardized model evaluation
metrics used across the project.

Supported Metrics
-----------------
- Accuracy
- Precision
- Recall
- F1 Score
- ROC AUC
- Confusion Matrix

Used by:
- ML Models
- Benchmarking
- Evaluation Pipeline
"""

from typing import Dict

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score
)


class MetricsEvaluator:
    """
    ATHENA evaluation metrics utility.
    """

    @staticmethod
    def accuracy(
        y_true,
        y_pred
    ) -> float:
        """
        Calculate accuracy.
        """

        return float(
            accuracy_score(
                y_true,
                y_pred
            )
        )

    @staticmethod
    def precision(
        y_true,
        y_pred
    ) -> float:
        """
        Calculate precision.
        """

        return float(
            precision_score(
                y_true,
                y_pred,
                zero_division=0
            )
        )

    @staticmethod
    def recall(
        y_true,
        y_pred
    ) -> float:
        """
        Calculate recall.
        """

        return float(
            recall_score(
                y_true,
                y_pred,
                zero_division=0
            )
        )

    @staticmethod
    def f1(
        y_true,
        y_pred
    ) -> float:
        """
        Calculate F1 score.
        """

        return float(
            f1_score(
                y_true,
                y_pred,
                zero_division=0
            )
        )

    @staticmethod
    def roc_auc(
        y_true,
        y_proba
    ) -> float:
        """
        Calculate ROC AUC score.
        """

        try:

            return float(
                roc_auc_score(
                    y_true,
                    y_proba
                )
            )

        except ValueError:

            return 0.0

    @staticmethod
    def confusion(
        y_true,
        y_pred
    ) -> list:
        """
        Calculate confusion matrix.

        Returns
        -------
        list
        """

        return confusion_matrix(
            y_true,
            y_pred
        ).tolist()

    @classmethod
    def evaluate(
        cls,
        y_true,
        y_pred,
        y_proba
    ) -> Dict:
        """
        Generate complete evaluation report.

        Parameters
        ----------
        y_true

        y_pred

        y_proba

        Returns
        -------
        Dict
        """

        metrics = {
            "accuracy":
                cls.accuracy(
                    y_true,
                    y_pred
                ),
            "precision":
                cls.precision(
                    y_true,
                    y_pred
                ),
            "recall":
                cls.recall(
                    y_true,
                    y_pred
                ),
            "f1_score":
                cls.f1(
                    y_true,
                    y_pred
                ),
            "roc_auc":
                cls.roc_auc(
                    y_true,
                    y_proba
                )
        }

        return {
            "metrics":
                metrics,
            "confusion_matrix":
                cls.confusion(
                    y_true,
                    y_pred
                )
        }

    @staticmethod
    def classification_summary(
        report: Dict
    ) -> str:
        """
        Convert evaluation report
        into readable summary.

        Parameters
        ----------
        report : Dict

        Returns
        -------
        str
        """

        metrics = report["metrics"]

        return (
            f"Accuracy: "
            f"{metrics['accuracy']:.4f}, "
            f"Precision: "
            f"{metrics['precision']:.4f}, "
            f"Recall: "
            f"{metrics['recall']:.4f}, "
            f"F1: "
            f"{metrics['f1_score']:.4f}, "
            f"ROC-AUC: "
            f"{metrics['roc_auc']:.4f}"
        )