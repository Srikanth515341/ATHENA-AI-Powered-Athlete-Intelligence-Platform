"""
Injury Prediction Dashboard for ATHENA.
"""

import os
import sys

PROJECT_ROOT = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        "..",
        "..",
        ".."
    )
)

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import pandas as pd
import streamlit as st

from src.agents.prediction_agent import PredictionAgent


class InjuryPredictionDashboard:
    """
    Injury prediction interface.
    """

    def __init__(self):
        self.prediction_agent = PredictionAgent()

    def render(self):
        st.title("Injury Risk Prediction")

        st.markdown(
            "Enter athlete metrics to generate an injury risk prediction."
        )

        workload = st.number_input(
            "Workload",
            min_value=0.0,
            value=120.0
        )

        recovery_score = st.number_input(
            "Recovery Score",
            min_value=0.0,
            max_value=100.0,
            value=75.0
        )

        fatigue_score = st.number_input(
            "Fatigue Score",
            min_value=0.0,
            max_value=100.0,
            value=50.0
        )

        sleep_hours = st.number_input(
            "Sleep Hours",
            min_value=0.0,
            max_value=24.0,
            value=8.0
        )

        stress_score = st.number_input(
            "Stress Score",
            min_value=0.0,
            max_value=100.0,
            value=30.0
        )

        soreness_score = st.number_input(
            "Soreness Score",
            min_value=0.0,
            max_value=100.0,
            value=20.0
        )

        if st.button("Predict Risk"):

            athlete_features = pd.DataFrame(
                {
                    "workload": [workload],
                    "recovery_score": [recovery_score],
                    "fatigue_score": [fatigue_score],
                    "sleep_hours": [sleep_hours],
                    "stress_score": [stress_score],
                    "soreness_score": [soreness_score]
                }
            )

            try:

                report = (
                    self.prediction_agent
                    .generate_prediction_report(
                        athlete_id=1,
                        athlete_features=athlete_features
                    )
                )

                st.success(
                    "Prediction generated successfully."
                )

                col1, col2, col3 = st.columns(3)

                with col1:
                    st.metric(
                        "Risk Score",
                        round(
                            report["risk_score"],
                            4
                        )
                    )

                with col2:
                    st.metric(
                        "Risk %",
                        round(
                            report["risk_percentage"],
                            2
                        )
                    )

                with col3:
                    st.metric(
                        "Category",
                        report["risk_category"]
                    )

            except Exception as error:

                st.error(
                    f"Prediction failed: {error}"
                )


def render():
    dashboard = (
        InjuryPredictionDashboard()
    )

    dashboard.render()


if __name__ == "__main__":
    render()