"""
Prediction Dashboard for ATHENA.

This page allows coaches and analysts to:

- Generate injury risk predictions
- View risk scores
- View risk categories
- View prediction summaries

Used by:
- Streamlit Dashboard
"""

import pandas as pd
import streamlit as st

from src.agents.prediction_agent import (
    PredictionAgent
)


class PredictionDashboard:
    """
    Prediction dashboard page.
    """

    def __init__(self):
        self.prediction_agent = (
            PredictionAgent()
        )

    def render(self):
        """
        Render prediction dashboard.
        """

        st.title(
            "Injury Risk Prediction"
        )

        st.markdown(
            """
            Enter athlete feature values to
            generate an injury risk prediction.
            """
        )

        athlete_id = st.number_input(
            "Athlete ID",
            min_value=1,
            step=1
        )

        workload = st.number_input(
            "Workload",
            min_value=0.0,
            value=100.0
        )

        sleep_hours = st.number_input(
            "Sleep Hours",
            min_value=0.0,
            max_value=24.0,
            value=8.0
        )

        fatigue_score = st.slider(
            "Fatigue Score",
            min_value=0,
            max_value=100,
            value=30
        )

        recovery_score = st.slider(
            "Recovery Score",
            min_value=0,
            max_value=100,
            value=70
        )

        stress_score = st.slider(
            "Stress Score",
            min_value=0,
            max_value=100,
            value=25
        )

        soreness_score = st.slider(
            "Soreness Score",
            min_value=0,
            max_value=100,
            value=20
        )

        if st.button(
            "Generate Prediction"
        ):

            athlete_features = pd.DataFrame(
                [
                    {
                        "athlete_id":
                            athlete_id,
                        "workload":
                            workload,
                        "sleep_hours":
                            sleep_hours,
                        "fatigue_score":
                            fatigue_score,
                        "recovery_score":
                            recovery_score,
                        "stress_score":
                            stress_score,
                        "soreness_score":
                            soreness_score
                    }
                ]
            )

            try:

                report = (
                    self.prediction_agent
                    .generate_prediction_report(
                        athlete_id=athlete_id,
                        athlete_features=(
                            athlete_features
                        )
                    )
                )

                st.success(
                    "Prediction generated successfully."
                )

                col1, col2, col3 = (
                    st.columns(3)
                )

                with col1:
                    st.metric(
                        "Risk Score",
                        f"{report['risk_score']:.4f}"
                    )

                with col2:
                    st.metric(
                        "Risk %",
                        (
                            f"{report['risk_percentage']:.2f}%"
                        )
                    )

                with col3:
                    st.metric(
                        "Category",
                        report[
                            "risk_category"
                        ]
                    )

                st.subheader(
                    "Prediction Summary"
                )

                st.json(
                    report
                )

            except Exception as error:

                st.error(
                    f"Prediction failed: {error}"
                )


def render():
    """
    Streamlit page entry.
    """

    page = PredictionDashboard()

    page.render()


if __name__ == "__main__":
    render()