"""
Feature Importance Module for ATHENA.

This module generates feature importance information
from trained machine learning models.

Supported Models
----------------
- Logistic Regression
- Random Forest
- XGBoost
- LightGBM

Used by:
- Explainability Pipeline
- Dashboard
- Reporting
- AI Agents
"""

from typing import Dict
from typing import List

import pandas as pd

from src.utils.logger import get_logger


LOGGER = get_logger(__name__)


class FeatureImportanceAnalyzer:
    """
    Feature importance analysis service.
    """

    @staticmethod
    def extract_feature_importance(
        model,
        feature_names: List[str]
    ) -> Dict[str, float]:
        """
        Extract feature importance
        from ATHENA model wrappers.

        Parameters
        ----------
        model : object

        feature_names : List[str]

        Returns
        -------
        Dict[str, float]
        """

        importance = model.feature_importance(
            feature_names
        )

        return dict(
            sorted(
                importance.items(),
                key=lambda item: abs(item[1]),
                reverse=True
            )
        )

    @staticmethod
    def top_features(
        model,
        feature_names: List[str],
        top_n: int = 10
    ) -> Dict[str, float]:
        """
        Return top N features.

        Parameters
        ----------
        model : object

        feature_names : List[str]

        top_n : int

        Returns
        -------
        Dict[str, float]
        """

        importance = (
            FeatureImportanceAnalyzer
            .extract_feature_importance(
                model,
                feature_names
            )
        )

        return dict(
            list(
                importance.items()
            )[:top_n]
        )

    @staticmethod
    def importance_dataframe(
        model,
        feature_names: List[str]
    ) -> pd.DataFrame:
        """
        Convert feature importance
        into dataframe format.

        Parameters
        ----------
        model : object

        feature_names : List[str]

        Returns
        -------
        pd.DataFrame
        """

        importance = (
            FeatureImportanceAnalyzer
            .extract_feature_importance(
                model,
                feature_names
            )
        )

        dataframe = pd.DataFrame(
            {
                "feature": list(
                    importance.keys()
                ),
                "importance": list(
                    importance.values()
                )
            }
        )

        dataframe = dataframe.sort_values(
            by="importance",
            key=abs,
            ascending=False
        )

        return dataframe.reset_index(
            drop=True
        )

    @staticmethod
    def generate_report(
        model,
        feature_names: List[str]
    ) -> Dict:
        """
        Generate feature importance report.

        Parameters
        ----------
        model : object

        feature_names : List[str]

        Returns
        -------
        Dict
        """

        importance = (
            FeatureImportanceAnalyzer
            .extract_feature_importance(
                model,
                feature_names
            )
        )

        return {
            "feature_count": len(
                feature_names
            ),
            "top_features": dict(
                list(
                    importance.items()
                )[:10]
            ),
            "all_features": importance
        }

    @staticmethod
    def most_important_feature(
        model,
        feature_names: List[str]
    ) -> Dict:
        """
        Retrieve most important feature.

        Parameters
        ----------
        model : object

        feature_names : List[str]

        Returns
        -------
        Dict
        """

        importance = (
            FeatureImportanceAnalyzer
            .extract_feature_importance(
                model,
                feature_names
            )
        )

        feature, score = next(
            iter(
                importance.items()
            )
        )

        return {
            "feature": feature,
            "importance": float(score)
        }