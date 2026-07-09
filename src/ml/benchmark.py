"""
Model Benchmarking Module for ATHENA.

This module benchmarks all supported machine learning
models and ranks them according to evaluation metrics.

Supported Models
----------------
- Logistic Regression
- Random Forest
- XGBoost
- LightGBM

Used by:
- Training Pipeline
- Model Selection
- Reporting
"""

from typing import Dict
from typing import List

import pandas as pd

from src.ml.evaluate import ModelEvaluator
from src.utils.logger import get_logger


LOGGER = get_logger(__name__)


class ModelBenchmark:
    """
    ATHENA model benchmarking service.
    """

    def __init__(self):
        self.evaluator = ModelEvaluator()

    def benchmark(
        self,
        trained_models: Dict,
        x_test,
        y_test
    ) -> Dict:
        """
        Benchmark all trained models.

        Parameters
        ----------
        trained_models : Dict

        x_test

        y_test

        Returns
        -------
        Dict
        """

        LOGGER.info(
            "Starting model benchmark"
        )

        results = self.evaluator.compare_models(
            trained_models=trained_models,
            x_test=x_test,
            y_test=y_test
        )

        LOGGER.info(
            "Benchmark completed"
        )

        return results

    def ranking(
        self,
        benchmark_results: Dict,
        metric: str = "roc_auc"
    ) -> List[Dict]:
        """Rank models based on a metric.

        Parameters
        ----------
        benchmark_results : Dict

        metric : str

        Returns
        -------
        List[Dict]
        """

        ranking = []

        for (
            model_name,
            result
        ) in benchmark_results.items():

            ranking.append({
                "model_name": model_name,
                "score": result[
                    "metrics"
                ][metric]
            })

        ranking.sort(
            key=lambda item: item["score"],
            reverse=True
        )

        return ranking

    def best_model(
        self,
        benchmark_results: Dict,
        metric: str = "roc_auc"
    ) -> Dict:
        """
        Retrieve top-performing model.

        Parameters
        ----------
        benchmark_results : Dict

        metric : str

        Returns
        -------
        Dict
        """

        ranked_models = self.ranking(
            benchmark_results,
            metric
        )

        return ranked_models[0]

    def benchmark_dataframe(
        self,
        benchmark_results: Dict
    ) -> pd.DataFrame:
        """
        Convert benchmark results into
        a tabular dataframe.

        Parameters
        ----------
        benchmark_results : Dict

        Returns
        -------
        pd.DataFrame
        """

        rows = []

        for (
            model_name,
            report
        ) in benchmark_results.items():

            metrics = report["metrics"]

            rows.append({
                "model_name": model_name,
                "accuracy": metrics["accuracy"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1_score": metrics["f1_score"],
                "roc_auc": metrics["roc_auc"]
            })

        dataframe = pd.DataFrame(rows)

        dataframe = dataframe.sort_values(
            by="roc_auc",
            ascending=False
        )

        return dataframe.reset_index(
            drop=True
        )

    def generate_report(
        self,
        benchmark_results: Dict
    ) -> Dict:
        """
        Generate benchmark summary report.

        Parameters
        ----------
        benchmark_results : Dict

        Returns
        -------
        Dict
        """

        best_model = self.best_model(
            benchmark_results
        )

        ranking = self.ranking(
            benchmark_results
        )

        return {
            "best_model": best_model,
            "ranking": ranking,
            "model_count": len(
                benchmark_results
            )
        }