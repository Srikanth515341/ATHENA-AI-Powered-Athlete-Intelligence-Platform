"""
Explainability Report Generator for ATHENA.

This module generates standardized explainability reports
using SHAP outputs and feature importance analysis.

Used by:
- Explainability Pipeline
- Dashboard
- AI Coach Agent
- Recommendation Engine
"""

from typing import Dict
from pathlib import Path

from src.utils.helpers import save_json
from src.utils.logger import get_logger


LOGGER = get_logger(__name__)


class ExplainabilityReportGenerator:
    """
    Explainability reporting service.
    """

    REPORT_DIRECTORY = Path(
        "reports/explainability"
    )

    def __init__(self):
        self.REPORT_DIRECTORY.mkdir(
            parents=True,
            exist_ok=True
        )

    def generate_global_report(
        self,
        feature_importance: Dict[str, float]
    ) -> Dict:
        """
        Generate global explainability report.

        Parameters
        ----------
        feature_importance : Dict[str, float]

        Returns
        -------
        Dict
        """

        top_10_features = dict(
            list(
                feature_importance.items()
            )[:10]
        )

        report = {
            "report_type": "global_explainability",
            "feature_count": len(
                feature_importance
            ),
            "top_features": top_10_features,
            "all_features": feature_importance
        }

        return report

    def generate_local_report(
        self,
        athlete_id: int,
        explanation: Dict[str, float]
    ) -> Dict:
        """
        Generate local athlete explanation report.

        Parameters
        ----------
        athlete_id : int

        explanation : Dict[str, float]

        Returns
        -------
        Dict
        """

        top_positive = dict(
            sorted(
                explanation.items(),
                key=lambda item: item[1],
                reverse=True
            )[:5]
        )

        top_negative = dict(
            sorted(
                explanation.items(),
                key=lambda item: item[1]
            )[:5]
        )

        return {
            "report_type": "local_explainability",
            "athlete_id": athlete_id,
            "top_risk_increasing_features":
                top_positive,
            "top_risk_decreasing_features":
                top_negative,
            "full_explanation":
                explanation
        }

    def generate_summary_report(
        self,
        athlete_id: int,
        risk_score: float,
        feature_importance: Dict[str, float]
    ) -> Dict:
        """
        Generate explainability summary report.

        Parameters
        ----------
        athlete_id : int

        risk_score : float

        feature_importance : Dict[str, float]

        Returns
        -------
        Dict
        """

        top_features = dict(
            list(
                feature_importance.items()
            )[:5]
        )

        return {
            "athlete_id": athlete_id,
            "risk_score": round(
                risk_score,
                4
            ),
            "risk_percentage": round(
                risk_score * 100,
                2
            ),
            "top_contributing_features":
                top_features
        }

    def save_report(
        self,
        report: Dict,
        filename: str
    ) -> str:
        """
        Save report as JSON.

        Parameters
        ----------
        report : Dict

        filename : str

        Returns
        -------
        str
        """

        file_path = (
            self.REPORT_DIRECTORY
            /
            filename
        )

        save_json(
            report,
            file_path
        )

        LOGGER.info(
            "Explainability report saved: %s",
            file_path
        )

        return str(file_path)

    def generate_and_save(
        self,
        report: Dict,
        filename: str
    ) -> str:
        """
        Generate and persist report.

        Parameters
        ----------
        report : Dict

        filename : str

        Returns
        -------
        str
        """

        return self.save_report(
            report=report,
            filename=filename
        )