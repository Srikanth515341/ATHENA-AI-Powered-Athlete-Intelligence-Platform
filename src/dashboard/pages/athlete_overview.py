"""
Athlete Overview Dashboard for ATHENA.

This page provides:

- Athlete Profile
- Injury History
- Training Summary
- Latest Prediction
- Latest Recommendation

Used by:
- Streamlit Dashboard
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

import streamlit as st

from src.agents.data_agent import DataAgent


class AthleteOverviewDashboard:
    """
    Athlete overview page.
    """

    def __init__(self):
        self.data_agent = DataAgent()

    def render(self):
        """
        Render athlete overview page.
        """

        st.title("Athlete Overview")

        athlete_id = st.number_input(
            label="Athlete ID",
            min_value=1,
            step=1
        )

        if st.button("Load Athlete"):

            snapshot = (
                self.data_agent
                .athlete_dashboard_snapshot(
                    athlete_id
                )
            )

            profile = snapshot.get(
                "profile"
            )

            if profile is None:

                st.error(
                    "Athlete not found."
                )

                return

            st.subheader(
                "Athlete Profile"
            )

            col1, col2, col3, col4 = st.columns(4)

            with col1:
                st.metric(
                    "Athlete ID",
                    profile["athlete_id"]
                )

            with col2:
                st.metric(
                    "Age",
                    profile["age"]
                )

            with col3:
                st.metric(
                    "Sport",
                    profile["sport"]
                )

            with col4:
                st.metric(
                    "Position",
                    profile["position"]
                )

            st.write(
                f"**Name:** {profile['athlete_name']}"
            )

            st.divider()

            st.subheader(
                "Injury History"
            )

            injuries = snapshot["injuries"]

            st.metric(
                "Total Injuries",
                injuries["injury_count"]
            )

            if injuries["injuries"]:

                st.dataframe(
                    injuries["injuries"],
                    use_container_width=True
                )

            else:

                st.info(
                    "No injury history available."
                )

            st.divider()

            st.subheader(
                "Recent Training Sessions"
            )

            training = snapshot["training"]

            st.metric(
                "Sessions",
                training["session_count"]
            )

            if training["sessions"]:

                st.dataframe(
                    training["sessions"],
                    use_container_width=True
                )

            else:

                st.info(
                    "No training sessions available."
                )

            st.divider()

            st.subheader(
                "Latest Prediction"
            )

            prediction = snapshot.get(
                "prediction"
            )

            if prediction:

                col1, col2, col3 = st.columns(3)

                with col1:
                    st.metric(
                        "Risk Score",
                        round(
                            prediction["risk_score"],
                            4
                        )
                    )

                with col2:
                    st.metric(
                        "High Risk",
                        str(
                            prediction["high_risk"]
                        )
                    )

                with col3:
                    st.metric(
                        "Model",
                        prediction["model_name"]
                    )

            else:

                st.info(
                    "No prediction available."
                )

            st.divider()

            st.subheader(
                "Latest Recommendation"
            )

            recommendation = snapshot.get(
                "recommendation"
            )

            if recommendation:

                st.text_area(
                    label="Recommendation",
                    value=recommendation[
                        "recommendation"
                    ],
                    height=150
                )

            else:

                st.info(
                    "No recommendation available."
                )


def render():
    """
    Streamlit entry point.
    """

    dashboard = AthleteOverviewDashboard()

    dashboard.render()


if __name__ == "__main__":
    render()