"""
Prediction Pipeline for ATHENA.

This pipeline executes the complete prediction workflow:

1. Load Feature Data
2. Apply Feature Engineering
3. Apply Preprocessing
4. Load Trained Model
5. Generate Predictions
6. Generate Risk Scores
7. Store Predictions

Used by:
- main.py --mode predict
"""

from typing import Dict

import pandas as pd

from src.feature_engineering.feature_pipeline import (
    FeatureEngineeringPipeline
)
from src.ml.predict import (
    Predictor
)
from src.agents.prediction_agent import (
    PredictionAgent
)
from src.utils.logger import (
    get_logger
)


LOGGER = get_logger(__name__)


class PredictionPipeline:
    """
    ATHENA prediction pipeline.
    """

    def __init__(
        self,
        model_name: str = "lightgbm"
    ):
        self.model_name = model_name

        self.feature_pipeline = (
            FeatureEngineeringPipeline()
        )

        self.predictor = Predictor(
            model_name=model_name
        )

        self.prediction_agent = (
            PredictionAgent(
                model_name=model_name
            )
        )

    def prepare_features(
        self,
        dataframe: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Apply feature engineering.

        Parameters
        ----------
        dataframe : pd.DataFrame

        Returns
        -------
        pd.DataFrame
        """

        LOGGER.info(
            "Generating prediction features"
        )

        return (
            self.feature_pipeline.run(
                dataframe
            )
        )

    def predict(
        self,
        dataframe: pd.DataFrame
    ) -> Dict:
        """
        Generate batch predictions.

        Parameters
        ----------
        dataframe : pd.DataFrame

        Returns
        -------
        Dict
        """

        processed_dataframe = (
            self.prepare_features(
                dataframe
            )
        )

        predictions = (
            self.predictor.predict(
                processed_dataframe
            )
        )

        probabilities = (
            self.predictor.predict_probability(
                processed_dataframe
            )
        )

        return {
            "predictions":
                predictions.tolist(),
            "risk_scores":
                probabilities.tolist()
        }

    def predict_athlete(
        self,
        athlete_id: int,
        athlete_features: pd.DataFrame
    ) -> Dict:
        """
        Predict injury risk for a single athlete.

        Parameters
        ----------
        athlete_id : int

        athlete_features : pd.DataFrame

        Returns
        -------
        Dict
        """

        engineered_features = (
            self.prepare_features(
                athlete_features
            )
        )

        report = (
            self.prediction_agent
            .predict_and_save(
                athlete_id=athlete_id,
                athlete_features=(
                    engineered_features
                )
            )
        )

        LOGGER.info(
            "Prediction completed for athlete %s",
            athlete_id
        )

        return report

    def generate_prediction_report(
        self,
        athlete_id: int,
        athlete_features: pd.DataFrame
    ) -> Dict:
        """
        Generate structured prediction report.

        Parameters
        ----------
        athlete_id : int

        athlete_features : pd.DataFrame

        Returns
        -------
        Dict
        """

        return self.predict_athlete(
            athlete_id,
            athlete_features
        )

    def run(self):
        """
        Pipeline entry point.

        Notes
        -----
        Data source integration will be
        connected during deployment.
        """

        LOGGER.info(
            "Prediction pipeline started"
        )

        LOGGER.info(
            "Waiting for athlete data source integration"
        )