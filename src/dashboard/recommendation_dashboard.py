"""
Recommendation Dashboard for ATHENA.

This page allows users to:

- View athlete risk information
- Review top risk factors
- Generate recommendations
- Display recommendation reports

Used by:
- Streamlit Dashboard
"""

import streamlit as st

from src.agents.recommendation_agent import (
    RecommendationAgent
)


class RecommendationDashboard:
    """
    Recommendation dashboard page.
    """

    def __init__(self):
        self.recommendation_agent = (
            RecommendationAgent()
        )

    def render(self):
        """
        Render dashboard page.
        """

        st.title(
            "Athlete Recommendations"
        )

        st.markdown(
            """
            Generate coaching recommendations
            based on athlete injury risk.
            """
        )

        athlete_id = st.number_input(
            "Athlete ID",
            min_value=1,
            step=1
        )

        risk_score = st.slider(
            "Risk Score",
            min_value=0.0,
            max_value=1.0,
            value=0.50,
            step=0.01
        )

        st.subheader(
            "Top Risk Factors"
        )

        factor_1 = st.text_input(
            "Risk Factor 1",
            value="fatigue_score"
        )

        factor_2 = st.text_input(
            "Risk Factor 2",
            value="workload"
        )

        factor_3 = st.text_input(
            "Risk Factor 3",
            value="recovery_score"
        )

        factor_4 = st.text_input(
            "Risk Factor 4",
            value="sleep_hours"
        )

        factor_5 = st.text_input(
            "Risk Factor 5",
            value="stress_score"
        )

        if st.button(
            "Generate Recommendations"
        ):

            top_risk_factors = {
                factor_1: 1.0,
                factor_2: 0.9,
                factor_3: 0.8,
                factor_4: 0.7,
                factor_5: 0.6
            }

            report = (
                self.recommendation_agent
                .create_report(
                    athlete_id=athlete_id,
                    risk_score=risk_score,
                    top_risk_factors=top_risk_factors
                )
            )

            st.success(
                "Recommendations generated successfully."
            )

            st.subheader(
                "Recommendation Report"
            )

            st.metric(
                "Athlete ID",
                athlete_id
            )

            st.metric(
                "Risk Score",
                f"{risk_score:.2%}"
            )

            st.subheader(
                "Recommended Actions"
            )

            for index, recommendation in enumerate(
                report["recommendations"],
                start=1
            ):
                st.write(
                    f"{index}. {recommendation}"
                )

            st.subheader(
                "Raw Output"
            )

            st.json(
                report
            )


def render():
    """
    Streamlit entry point.
    """

    dashboard = (
        RecommendationDashboard()
    )

    dashboard.render()


if __name__ == "__main__":
    render()