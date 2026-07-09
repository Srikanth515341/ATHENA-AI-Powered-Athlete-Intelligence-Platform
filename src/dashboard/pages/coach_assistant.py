"""
Coach Assistant Dashboard for ATHENA.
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


class CoachAssistantDashboard:
    """
    AI Coach Assistant dashboard.
    """

    def render(self):

        st.title(
            "AI Coach Assistant"
        )

        st.markdown(
            """
            Generate coaching insights and recommendations
            based on athlete risk, workload, recovery,
            and performance indicators.
            """
        )

        athlete_name = st.text_input(
            "Athlete Name",
            value="John Doe"
        )

        risk_score = st.slider(
            "Risk Score",
            min_value=0.0,
            max_value=1.0,
            value=0.38,
            step=0.01
        )

        workload = st.number_input(
            "Workload",
            value=120.0
        )

        recovery_score = st.number_input(
            "Recovery Score",
            value=75.0
        )

        fatigue_score = st.number_input(
            "Fatigue Score",
            value=50.0
        )

        if st.button(
            "Generate Coach Report"
        ):

            if risk_score < 0.40:
                risk_level = "LOW"
            elif risk_score < 0.70:
                risk_level = "MODERATE"
            else:
                risk_level = "HIGH"

            report = f"""
Athlete: {athlete_name}

Current Risk Level: {risk_level}

Risk Score: {round(risk_score * 100, 2)}%

Workload Assessment:
- Current workload is {workload}

Recovery Assessment:
- Recovery score is {recovery_score}

Fatigue Assessment:
- Fatigue score is {fatigue_score}

Recommended Actions:
1. Monitor athlete readiness daily.
2. Maintain appropriate recovery protocols.
3. Track fatigue and workload trends.
4. Adjust training intensity when risk increases.
5. Encourage consistent sleep and recovery habits.
"""

            st.success(
                "Coach report generated successfully."
            )

            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric(
                    "Risk Level",
                    risk_level
                )

            with col2:
                st.metric(
                    "Risk Score (%)",
                    round(
                        risk_score * 100,
                        2
                    )
                )

            with col3:
                st.metric(
                    "Recovery Score",
                    recovery_score
                )

            st.subheader(
                "Coach Summary"
            )

            st.text_area(
                label="Report",
                value=report,
                height=350
            )


def render():

    dashboard = (
        CoachAssistantDashboard()
    )

    dashboard.render()


if __name__ == "__main__":
    render()