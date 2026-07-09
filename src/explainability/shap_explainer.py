"""
SHAP Explainability Module for ATHENA.

This module generates SHAP explanations for injury
prediction models.

Features
--------
- Global Feature Importance
- Local Explanations
- SHAP Summary Values
- SHAP Report Generation

Used by:
- Explainability Pipeline
- Dashboard
- AI Agents
"""

from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import shap

from src.utils.logger import get_logger
from src.utils.helpers import save_pickle


LOGGER = get_logger(__name__)


class SHAPExplainer:
    """
    SHAP explainability service.
    """

    ARTIFACT_DIRECTORY = Path(
        "models_artifacts/shap_artifacts"
    )

    def __init__(
        self,
        model
    ):
        self.model = model
        self.explainer = None

    def initialize_explainer(
        self,
        background_data: pd.DataFrame
    ) -> None:
        """
        Initialize SHAP explainer.

        Parameters
        ----------
        background_data : pd.DataFrame
        """

        model_instance = self.model.get_model()

        self.explainer = shap.Explainer(
            model_instance,
            background_data
        )

        LOGGER.info(
            "SHAP explainer initialized"
        )

    def calculate_shap_values(
        self,
        data: pd.DataFrame
    ):
        """
        Generate SHAP values.

        Parameters
        ----------
        data : pd.DataFrame

        Returns
        -------
        shap.Explanation
        """

        if self.explainer is None:
            raise ValueError(
                "SHAP explainer has not been initialized."
            )

        LOGGER.info(
            "Calculating SHAP values"
        )

        return self.explainer(data)

    def global_feature_importance(
        self,
        shap_values,
        feature_names
    ) -> Dict[str, float]:
        """
        Generate global feature importance.

        Parameters
        ----------
        shap_values

        feature_names

        Returns
        -------
        Dict[str, float]
        """

        importance_scores = np.abs(
            shap_values.values
        ).mean(axis=0)

        feature_importance = {
            feature: float(score)
            for feature, score in zip(
                feature_names,
                importance_scores
            )
        }

        return dict(
            sorted(
                feature_importance.items(),
                key=lambda item: item[1],
                reverse=True
            )
        )

    def explain_single_prediction(
        self,
        shap_values,
        row_index: int,
        feature_names
    ) -> Dict:
        """
        Generate local explanation.

        Parameters
        ----------
        shap_values

        row_index : int

        feature_names : list

        Returns
        -------
        Dict
        """

        explanation = {}

        values = shap_values.values[row_index]

        for feature, value in zip(
            feature_names,
            values
        ):
            explanation[
                feature
            ] = float(value)

        explanation = dict(
            sorted(
                explanation.items(),
                key=lambda item: abs(item[1]),
                reverse=True
            )
        )

        return explanation

    def top_features(
        self,
        shap_values,
        feature_names,
        top_n: int = 10
    ) -> Dict:
        """
        Return top contributing features.

        Parameters
        ----------
        shap_values

        feature_names

        top_n : int

        Returns
        -------
        Dict
        """

        global_importance = (
            self.global_feature_importance(
                shap_values,
                feature_names
            )
        )

        return dict(
            list(
                global_importance.items()
            )[:top_n]
        )

    def save_shap_values(
        self,
        shap_values,
        filename: str
    ) -> str:
        """
        Save generated SHAP values.

        Parameters
        ----------
        shap_values

        filename : str

        Returns
        -------
        str
        """

        self.ARTIFACT_DIRECTORY.mkdir(
            parents=True,
            exist_ok=True
        )

        file_path = (
            self.ARTIFACT_DIRECTORY
            /
            filename
        )

        save_pickle(
            shap_values,
            file_path
        )

        LOGGER.info(
            "SHAP values saved: %s",
            file_path
        )

        return str(file_path)

    def generate_report(
        self,
        shap_values,
        feature_names
    ) -> Dict:
        """
        Generate explainability report.

        Parameters
        ----------
        shap_values

        feature_names

        Returns
        -------
        Dict
        """

        return {
            "top_features": self.top_features(
                shap_values,
                feature_names
            ),
            "feature_importance": (
                self.global_feature_importance(
                    shap_values,
                    feature_names
                )
            )
        }