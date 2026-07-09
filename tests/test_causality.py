"""
Tests for ATHENA causality layer.
"""

from unittest.mock import MagicMock
from unittest.mock import patch

import pandas as pd

from src.causality.causal_report import (
    CausalReportGenerator
)
from src.causality.dowhy_analysis import (
    DoWhyAnalysis
)
from src.causality.econml_analysis import (
    EconMLAnalysis
)


def test_causal_report_combination():
    """
    Test report merging.
    """

    generator = (
        CausalReportGenerator()
    )

    dowhy_report = {
        "treatment": "workload",
        "outcome": "injury",
        "causal_effect": 0.25
    }

    econml_report = {
        "average_treatment_effect": 0.20
    }

    report = generator.combine_reports(
        dowhy_report=dowhy_report,
        econml_report=econml_report
    )

    assert "dowhy" in report

    assert "econml" in report


def test_executive_summary():
    """
    Test executive summary generation.
    """

    generator = (
        CausalReportGenerator()
    )

    report = {
        "dowhy": {
            "treatment": "workload",
            "outcome": "injury",
            "causal_effect": 0.30
        },
        "econml": {
            "average_treatment_effect": 0.20
        }
    }

    summary = (
        generator.executive_summary(
            report
        )
    )

    assert (
        summary["treatment"]
        == "workload"
    )

    assert (
        summary["outcome"]
        == "injury"
    )


@patch(
    "src.causality.dowhy_analysis.CausalModel"
)
def test_dowhy_model_build(
    mock_model
):
    """
    Test DoWhy model creation.
    """

    dataframe = pd.DataFrame(
        {
            "workload": [100, 120],
            "injury": [0, 1]
        }
    )

    analysis = DoWhyAnalysis(
        dataframe=dataframe,
        treatment="workload",
        outcome="injury",
        common_causes=[]
    )

    analysis.build_model()

    assert (
        analysis.model
        is not None
    )


def test_generate_report():
    """
    Test report generation.
    """

    analysis = MagicMock()

    analysis.value = 0.25

    causal = DoWhyAnalysis(
        dataframe=pd.DataFrame(),
        treatment="workload",
        outcome="injury",
        common_causes=[]
    )

    causal.estimate = analysis

    report = (
        causal.generate_report()
    )

    assert (
        report["treatment"]
        == "workload"
    )

    assert (
        report["outcome"]
        == "injury"
    )

    assert (
        report["causal_effect"]
        == 0.25
    )


def test_econml_average_effect():
    """
    Test average treatment effect.
    """

    analysis = EconMLAnalysis(
        dataframe=pd.DataFrame(),
        treatment_column="workload",
        outcome_column="injury",
        feature_columns=[]
    )

    analysis.treatment_effects = [
        0.10,
        0.20,
        0.30
    ]

    effect = (
        analysis.average_treatment_effect()
    )

    assert (
        round(effect, 2)
        == 0.20
    )


def test_full_causal_report():
    """
    Test complete report creation.
    """

    generator = (
        CausalReportGenerator()
    )

    report = (
        generator.generate_report(
            dowhy_report={
                "treatment": "workload",
                "outcome": "injury",
                "causal_effect": 0.30
            },
            econml_report={
                "average_treatment_effect": 0.20
            }
        )
    )

    assert "summary" in report

    assert "details" in report


def test_average_effect_exists():
    """
    Verify average effect field.
    """

    generator = (
        CausalReportGenerator()
    )

    report = generator.generate_report(
        dowhy_report={
            "treatment": "workload",
            "outcome": "injury",
            "causal_effect": 0.40
        },
        econml_report={
            "average_treatment_effect": 0.20
        }
    )

    assert (
        "average_effect"
        in report["summary"]
    )