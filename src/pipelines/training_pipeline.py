"""
Training Pipeline for ATHENA.

This pipeline executes the complete training workflow:

1. Load Data
2. Validate Data
3. Preprocess Data
4. Feature Engineering
5. Train Models
6. Benchmark Models
7. Save Models
8. Generate Reports

Used by:
- main.py --mode train
"""

from typing import Dict

from sklearn.model_selection import (
    train_test_split
)

from src.feature_engineering.feature_pipeline import (
    FeatureEngineeringPipeline
)
from src.data_processing.preprocessing_pipeline import (
    PreprocessingPipeline
)
from src.ml.train import (
    ModelTrainer
)
from src.ml.benchmark import (
    ModelBenchmark
)
from src.utils.logger import (
    get_logger
)
from src.utils.seed import (
    set_seed
)


LOGGER = get_logger(__name__)


class TrainingPipeline:
    """
    End-to-end ATHENA training pipeline.
    """

    def __init__(self):
        self.feature_pipeline = (
            FeatureEngineeringPipeline()
        )

        self.preprocessing_pipeline = (
            PreprocessingPipeline()
        )

        self.model_trainer = (
            ModelTrainer()
        )

        self.benchmark = (
            ModelBenchmark()
        )

    def prepare_dataset(
        self,
        dataframe,
        target_column: str
    ):
        """
        Prepare dataset for training.

        Parameters
        ----------
        dataframe

        target_column : str

        Returns
        -------
        tuple
        """

        LOGGER.info(
            "Starting feature engineering"
        )

        dataframe = (
            self.feature_pipeline.run(
                dataframe
            )
        )

        y = dataframe[target_column]

        x = dataframe.drop(
            columns=[target_column]
        )

        numeric_columns = (
            x.select_dtypes(
                include=["number"]
            )
            .columns
            .tolist()
        )

        LOGGER.info(
            "Starting preprocessing"
        )

        x_processed, scaler = (
            self.preprocessing_pipeline.process(
                dataframe=x,
                numeric_columns=numeric_columns
            )
        )

        return (
            x_processed,
            y,
            scaler
        )

    def train(
        self,
        dataframe,
        target_column: str
    ) -> Dict:
        """
        Execute training workflow.

        Parameters
        ----------
        dataframe

        target_column : str

        Returns
        -------
        Dict
        """

        set_seed(42)

        (
            x,
            y,
            scaler
        ) = self.prepare_dataset(
            dataframe,
            target_column
        )

        (
            x_train,
            x_test,
            y_train,
            y_test
        ) = train_test_split(
            x,
            y,
            test_size=0.20,
            random_state=42,
            stratify=y
        )

        LOGGER.info(
            "Training models"
        )

        trained_models = (
            self.model_trainer.train_all(
                x_train=x_train,
                y_train=y_train
            )
        )

        self.model_trainer.save_all(
            trained_models
        )

        LOGGER.info(
            "Benchmarking models"
        )

        benchmark_results = (
            self.benchmark.benchmark(
                trained_models,
                x_test,
                y_test
            )
        )

        best_model = (
            self.benchmark.best_model(
                benchmark_results
            )
        )

        LOGGER.info(
            "Training pipeline completed"
        )

        return {
            "trained_models":
                trained_models,
            "benchmark_results":
                benchmark_results,
            "best_model":
                best_model,
            "feature_columns":
                x.columns.tolist(),
            "scaler":
                scaler
        }

    def run(self):
        """
        Pipeline entry point.

        Notes
        -----
        Actual data loading will be wired
        during dataset integration.
        """

        LOGGER.info(
            "Training pipeline started"
        )

        LOGGER.info(
            "Waiting for dataset integration"
        )