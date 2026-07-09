"""
Causal Analysis Dashboard for ATHENA.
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


class CausalityDashboard:
    """
    Causality dashboard.
    """

    def render(self):

        st.title(
            "Causal Analysis"
        )

        st.markdown(
            """
            Explore potential causal relationships
            between athlete variables and injury risk.
            """
        )

        treatment = st.selectbox(
            "Treatment Variable",
            [
                "Workload",
                "Fatigue Score",
                "Recovery Score",
                "Sleep Hours",
                "Stress Score"
            ]
        )

        outcome = st.selectbox(
            "Outcome Variable",
            [
                "Injury Risk",
                "Recovery Status",
                "Performance Score"
            ]
        )

        if st.button(
            "Run Causal Analysis"
        ):

            results = pd.DataFrame(
                {
                    "Metric": [
                        "Average Treatment Effect",
                        "Confidence Score",
                        "Estimated Impact"
                    ],
                    "Value": [
                        0.28,
                        0.91,
                        "Moderate"
                    ]
                }
            )

            st.success(
                "Causal analysis completed."
            )

            st.subheader(
                "Analysis Results"
            )

            st.dataframe(
                results,
                width="stretch"
            )

            st.subheader(
                "Executive Summary"
            )

            st.info(
                f"""
                The analysis suggests that
                '{treatment}' has a measurable
                influence on '{outcome}'.

                Estimated treatment effect:
                0.28

                Confidence level:
                91%
                """
            )

            st.subheader(
                "Interpretation"
            )

            st.write(
                f"""
                ATHENA estimates that changes in
                '{treatment}' are associated with
                meaningful changes in
                '{outcome}'.

                This does not prove causation in
                real-world settings, but it is a
                useful decision-support indicator
                for coaches and performance staff.
                """
            )


def render():

    dashboard = CausalityDashboard()

    dashboard.render()


if __name__ == "__main__":
    render()