"""
Causal Report Generator for ATHENA.

This module consolidates causal analysis results from:

- DoWhy
- EconML

and generates standardized reports for:

- Dashboard
- Reports
- AI Coach Assistant
- Management Insights

Used by:
- Causality Pipeline
"""

from pathlib import Path
from typing import Dict

from src.utils.helpers import save_json
from src.utils.logger import get_logger


LOGGER = get_logger(__name__)


class CausalReportGenerator:
    """
    Causal report generation service.
    """

    REPORT_DIRECTORY = Path(
        "reports/causality"
    )

    def __init__(self):
        self.REPORT_DIRECTORY.mkdir(
            parents=True,
            exist_ok=True
        )

    def combine_reports(
        self,
        dowhy_report: Dict,
        econml_report: Dict
    ) -> Dict:
        """
        Combine causal reports.

        Parameters
        ----------
        dowhy_report : Dict

        econml_report : Dict

        Returns
        -------
        Dict
        """

        return {
            "analysis_type": "causal_analysis",
            "dowhy": dowhy_report,
            "econml": econml_report
        }

    def executive_summary(
        self,
        causal_report: Dict
    ) -> Dict:
        """
        Generate executive summary.

        Parameters
        ----------
        causal_report : Dict

        Returns
        -------
        Dict
        """

        dowhy_effect = (
            causal_report["dowhy"]
            .get("causal_effect", 0.0)
        )

        econml_effect = (
            causal_report["econml"]
            .get(
                "average_treatment_effect",
                0.0
            )
        )

        treatment = (
            causal_report["dowhy"]
            .get("treatment", "")
        )

        outcome = (
            causal_report["dowhy"]
            .get("outcome", "")
        )

        return {
            "treatment": treatment,
            "outcome": outcome,
            "dowhy_effect": dowhy_effect,
            "econml_effect": econml_effect,
            "average_effect": (
                dowhy_effect + econml_effect
            ) / 2
        }

    def generate_report(
        self,
        dowhy_report: Dict,
        econml_report: Dict
    ) -> Dict:
        """
        Generate final causal report.

        Parameters
        ----------
        dowhy_report : Dict

        econml_report : Dict

        Returns
        -------
        Dict
        """

        combined_report = (
            self.combine_reports(
                dowhy_report,
                econml_report
            )
        )

        summary = (
            self.executive_summary(
                combined_report
            )
        )

        return {
            "summary": summary,
            "details": combined_report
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
            "Causal report saved: %s",
            file_path
        )

        return str(file_path)

    def generate_and_save(
        self,
        dowhy_report: Dict,
        econml_report: Dict,
        filename: str
    ) -> str:
        """
        Generate and persist report.

        Parameters
        ----------
        dowhy_report : Dict

        econml_report : Dict

        filename : str

        Returns
        -------
        str
        """

        report = self.generate_report(
            dowhy_report,
            econml_report
        )

        return self.save_report(
            report,
            filename
        )