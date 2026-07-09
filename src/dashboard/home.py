"""
ATHENA Dashboard Home Page.

This is the landing page of the ATHENA platform.

Features
--------
- Platform Overview
- Key Metrics
- Athlete Intelligence Summary
- Navigation Hub

Used by:
- Streamlit Dashboard
"""

import streamlit as st


def render():
    """
    Render dashboard home page.
    """

    st.set_page_config(
        page_title="ATHENA",
        page_icon="🏃",
        layout="wide"
    )

    st.title(
        "ATHENA - AI-Powered Athlete Intelligence Platform"
    )

    st.markdown(
        """
        Welcome to ATHENA.

        ATHENA combines:

        - Machine Learning
        - Explainable AI
        - Counterfactual Analysis
        - Causal Inference
        - AI Coaching Agents

        to proactively identify athlete injury risk
        and support evidence-based coaching decisions.
        """
    )

    st.divider()

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            label="Athletes",
            value="--"
        )

    with col2:
        st.metric(
            label="Predictions",
            value="--"
        )

    with col3:
        st.metric(
            label="Recommendations",
            value="--"
        )

    with col4:
        st.metric(
            label="Risk Alerts",
            value="--"
        )

    st.divider()

    st.subheader(
        "Platform Capabilities"
    )

    st.markdown(
        """
        ✅ Injury Risk Prediction

        ✅ Explainable AI (SHAP)

        ✅ Counterfactual Recommendations

        ✅ Causal Analysis (DoWhy + EconML)

        ✅ AI Coach Assistant

        ✅ Athlete Intelligence Reporting

        ✅ PostgreSQL Data Management
        """
    )

    st.divider()

    st.subheader(
        "ATHENA Workflow"
    )

    st.markdown(
        """
        1. Collect Athlete Data

        2. Validate and Process Data

        3. Generate Advanced Features

        4. Train Injury Prediction Models

        5. Explain Predictions

        6. Generate Recommendations

        7. Support Coaching Decisions
        """
    )


if __name__ == "__main__":
    render()