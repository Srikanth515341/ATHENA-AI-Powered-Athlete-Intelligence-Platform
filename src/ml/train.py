"""
Model Training Module for ATHENA.

This module trains and persists injury prediction models.

Supported Models
----------------
- Logistic Regression
- Random Forest
- XGBoost
- LightGBM

Used by:
- Training Pipeline
"""

from pathlib import Path
from typing import Dict

from src.models.logistic_regression import (
    LogisticRegressionModel
)
from src.models.random_forest import (
    RandomForestModel
)
from src.models.xgboost_model import (
    XGBoostModel
)
from src.models.lightgbm_model import (
    LightGBMModel
)
from src.utils.helpers import save_pickle
from src.utils.logger import get_logger


LOGGER = get_logger(__name__)


class ModelTrainer:
    """
    ATHENA model training service.
    """

    MODEL_DIRECTORY = Path(
        "models_artifacts/trained_models"
    )

    def __init__(self):
        self.models = {
            "logistic_regression":
                LogisticRegressionModel(),
            "random_forest":
                RandomForestModel(),
            "xgboost":
                XGBoostModel(),
            "lightgbm":
                LightGBMModel()
        }

    def train_model(
        self,
        model_name: str,
        x_train,
        y_train
    ):
        """
        Train a single model.

        Parameters
        ----------
        model_name : str

        x_train : pd.DataFrame

        y_train : pd.Series

        Returns
        -------
        object
            Trained model wrapper.
        """

        if model_name not in self.models:
            raise ValueError(
                f"Unsupported model: {model_name}"
            )

        LOGGER.info(
            "Training model: %s",
            model_name
        )

        model = self.models[model_name]

        model.train(
            x_train,
            y_train
        )

        LOGGER.info(
            "Training completed: %s",
            model_name
        )

        return model

    def train_all(
        self,
        x_train,
        y_train
    ) -> Dict:
        """
        Train all supported models.

        Parameters
        ----------
        x_train

        y_train

        Returns
        -------
        Dict
        """

        trained_models = {}

        for model_name in self.models:

            trained_models[
                model_name
            ] = self.train_model(
                model_name=model_name,
                x_train=x_train,
                y_train=y_train
            )

        return trained_models

    def save_model(
        self,
        model_name: str,
        model
    ) -> str:
        """
        Save trained model.

        Parameters
        ----------
        model_name : str

        model : object

        Returns
        -------
        str
        """

        self.MODEL_DIRECTORY.mkdir(
            parents=True,
            exist_ok=True
        )

        model_path = (
            self.MODEL_DIRECTORY
            /
            f"{model_name}.pkl"
        )

        save_pickle(
            model,
            model_path
        )

        LOGGER.info(
            "Model saved: %s",
            model_path
        )

        return str(model_path)

    def save_all(
        self,
        trained_models: Dict
    ) -> None:
        """
        Save all trained models.

        Parameters
        ----------
        trained_models : Dict
        """

        for (
            model_name,
            model
        ) in trained_models.items():

            self.save_model(
                model_name,
                model
            )