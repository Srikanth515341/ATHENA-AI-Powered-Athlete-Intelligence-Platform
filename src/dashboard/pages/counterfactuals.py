"""
Counterfactual Analysis Dashboard for ATHENA.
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
import pandas as pd


class CounterfactualDashboard:
    """
    Counterfactual analysis dashboard.
    """

    def render(self):

        st.title(
            "Counterfactual Analysis"
        )

        st.markdown(
            """
            Explore what changes could reduce
            athlete injury risk.
            """
        )

        workload = st.number_input(
            "Current Workload",
            value=120.0
        )

        fatigue = st.number_input(
            "Current Fatigue Score",
            value=50.0
        )

        sleep = st.number_input(
            "Current Sleep Hours",
            value=7.0
        )

        if st.button(
            "Generate Counterfactual Scenario"
        ):

            target_workload = max(
                workload - 20,
                0
            )

            target_fatigue = max(
                fatigue - 15,
                0
            )

            target_sleep = sleep + 1

            scenarios = pd.DataFrame(
                {
                    "Feature": [
                        "Workload",
                        "Fatigue Score",
                        "Sleep Hours"
                    ],
                    "Current Value": [
                        workload,
                        fatigue,
                        sleep
                    ],
                    "Recommended Value": [
                        target_workload,
                        target_fatigue,
                        target_sleep
                    ]
                }
            )

            st.success(
                "Counterfactual scenario generated."
            )

            st.subheader(
                "Recommended Changes"
            )

            st.dataframe(
                scenarios,
                width="stretch"
            )

            st.subheader(
                "Summary"
            )

            st.info(
                f"""
                To potentially lower injury risk,
                reduce workload from {workload} to
                {target_workload}, reduce fatigue
                from {fatigue} to {target_fatigue},
                and increase sleep from {sleep}
                to {target_sleep} hours.
                """
            )


def render():

    dashboard = CounterfactualDashboard()

    dashboard.render()


if __name__ == "__main__":
    render()