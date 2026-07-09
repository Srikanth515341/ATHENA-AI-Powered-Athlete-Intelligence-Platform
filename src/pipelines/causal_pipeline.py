"""
Causal Analysis Pipeline for ATHENA.

This pipeline executes the complete causal workflow:

1. Run DoWhy Analysis
2. Run EconML Analysis
3. Generate Combined Report
4. Save Causal Reports

Used by:
- Dashboard
- Coach Assistant
- Management Reports
"""

from typing import Dict

import pandas as pd

from src.causality.dowhy_analysis import (
    DoWhyAnalysis
)
from src.causality.econml_analysis import (
    EconMLAnalysis
)
from src.causality.causal_report import (
    CausalReportGenerator
)
from src.utils.logger import (
    get_logger
)


LOGGER = get_logger(__name__)


class CausalPipeline:
    """
    ATHENA causal inference pipeline.
    """

    def __init__(self):
        self.report_generator = (
            CausalReportGenerator()
        )

    def run_dowhy(
        self,
        dataframe: pd.DataFrame,
        treatment: str,
        outcome: str,
        common_causes: list[str]
    ) -> Dict:
        """
        Execute DoWhy analysis.

        Parameters
        ----------
        dataframe : pd.DataFrame

        treatment : str

        outcome : str

        common_causes : list[str]

        Returns
        -------
        Dict
        """

        LOGGER.info(
            "Running DoWhy analysis"
        )

        dowhy = DoWhyAnalysis(
            dataframe=dataframe,
            treatment=treatment,
            outcome=outcome,
            common_causes=common_causes
        )

        return dowhy.run()

    def run_econml(
        self,
        dataframe: pd.DataFrame,
        treatment_column: str,
        outcome_column: str,
        feature_columns: list[str]
    ) -> Dict:
        """
        Execute EconML analysis.

        Parameters
        ----------
        dataframe : pd.DataFrame

        treatment_column : str

        outcome_column : str

        feature_columns : list[str]

        Returns
        -------
        Dict
        """

        LOGGER.info(
            "Running EconML analysis"
        )

        econml = EconMLAnalysis(
            dataframe=dataframe,
            treatment_column=treatment_column,
            outcome_column=outcome_column,
            feature_columns=feature_columns
        )

        return econml.run()

    def generate_report(
        self,
        dowhy_report: Dict,
        econml_report: Dict
    ) -> Dict:
        """
        Generate combined causal report.

        Parameters
        ----------
        dowhy_report : Dict

        econml_report : Dict

        Returns
        -------
        Dict
        """

        return (
            self.report_generator
            .generate_report(
                dowhy_report=dowhy_report,
                econml_report=econml_report
            )
        )

    def save_report(
        self,
        dowhy_report: Dict,
        econml_report: Dict,
        filename: str
    ) -> str:
        """
        Generate and save report.

        Parameters
        ----------
        dowhy_report : Dict

        econml_report : Dict

        filename : str

        Returns
        -------
        str
        """

        return (
            self.report_generator
            .generate_and_save(
                dowhy_report=dowhy_report,
                econml_report=econml_report,
                filename=filename
            )
        )

    def run(
        self,
        dataframe: pd.DataFrame,
        treatment: str,
        outcome: str,
        common_causes: list[str],
        feature_columns: list[str],
        save_filename: str | None = None
    ) -> Dict:
        """
        Execute complete causal analysis workflow.

        Parameters
        ----------
        dataframe : pd.DataFrame

        treatment : str

        outcome : str

        common_causes : list[str]

        feature_columns : list[str]

        save_filename : str | None

        Returns
        -------
        Dict
        """

        LOGGER.info(
            "Starting causal pipeline"
        )

        dowhy_report = self.run_dowhy(
            dataframe=dataframe,
            treatment=treatment,
            outcome=outcome,
            common_causes=common_causes
        )

        econml_report = self.run_econml(
            dataframe=dataframe,
            treatment_column=treatment,
            outcome_column=outcome,
            feature_columns=feature_columns
        )

        final_report = (
            self.generate_report(
                dowhy_report,
                econml_report
            )
        )

        if save_filename:

            self.save_report(
                dowhy_report=dowhy_report,
                econml_report=econml_report,
                filename=save_filename
            )

        LOGGER.info(
            "Causal pipeline completed"
        )

        return final_report