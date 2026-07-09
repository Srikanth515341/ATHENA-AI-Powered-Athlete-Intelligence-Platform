"""
Pytest Configuration for ATHENA.

This module provides shared fixtures used across:

- Unit Tests
- Integration Tests
- ML Tests
- Database Tests

Used by:
- pytest
"""

import sys
import types
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    from langchain.schema import Document  # noqa: F401
except ModuleNotFoundError:
    from langchain_core.documents import Document

    schema_module = types.ModuleType("langchain.schema")
    schema_module.Document = Document
    sys.modules.setdefault("langchain.schema", schema_module)

    try:
        from langchain_community.vectorstores import FAISS
    except ModuleNotFoundError:
        from langchain.vectorstores import FAISS  # type: ignore

    vectorstores_module = types.ModuleType("langchain.vectorstores")
    vectorstores_module.FAISS = FAISS
    sys.modules.setdefault("langchain.vectorstores", vectorstores_module)


@pytest.fixture
def sample_athlete_dataframe():
    """
    Sample athlete dataset.

    Returns
    -------
    pd.DataFrame
    """

    return pd.DataFrame(
        {
            "athlete_id": [1, 2, 3],
            "workload": [120, 95, 150],
            "recovery_score": [70, 85, 60],
            "fatigue_score": [65, 35, 80],
            "sleep_hours": [7.5, 8.5, 6.0],
            "stress_score": [40, 20, 60],
            "soreness_score": [30, 15, 55],
            "injury": [1, 0, 1]
        }
    )


@pytest.fixture
def sample_feature_dataframe():
    """
    Feature-only dataset.

    Returns
    -------
    pd.DataFrame
    """

    return pd.DataFrame(
        {
            "workload": [120],
            "recovery_score": [70],
            "fatigue_score": [65],
            "sleep_hours": [7.5],
            "stress_score": [40],
            "soreness_score": [30]
        }
    )


@pytest.fixture
def sample_prediction_report():
    """
    Sample prediction report.

    Returns
    -------
    dict
    """

    return {
        "athlete_id": 1,
        "risk_score": 0.82,
        "risk_percentage": 82.0,
        "risk_category": "HIGH",
        "high_risk": True
    }


@pytest.fixture
def sample_recommendations():
    """
    Sample recommendation data.

    Returns
    -------
    dict
    """

    return {
        "fatigue_score": 0.42,
        "workload": 0.33,
        "recovery_score": -0.21
    }


@pytest.fixture
def sample_causal_report():
    """
    Sample causal report.

    Returns
    -------
    dict
    """

    return {
        "treatment": "workload",
        "outcome": "injury",
        "causal_effect": 0.18
    }


@pytest.fixture
def sample_explainability_report():
    """
    Sample explainability report.

    Returns
    -------
    dict
    """

    return {
        "top_features": {
            "fatigue_score": 0.42,
            "workload": 0.33,
            "recovery_score": 0.21
        }
    }