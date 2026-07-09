"""
Explainability Dashboard for ATHENA.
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


class ExplainabilityDashboard:
    """
    Explainability dashboard.
    """

    def render(self):
        st.title("Model Explainability")

        st.markdown(
            """
            Understand which factors contribute
            most to injury risk predictions.
            """
        )

        data = pd.DataFrame(
            {
                "Feature": [
                    "Workload",
                    "Fatigue Score",
                    "Recovery Score",
                    "Sleep Hours",
                    "Stress Score",
                    "Soreness Score"
                ],
                "Importance": [
                    0.32,
                    0.25,
                    0.18,
                    0.12,
                    0.08,
                    0.05
                ]
            }
        )

        st.subheader(
            "Feature Importance"
        )

        st.bar_chart(
            data.set_index("Feature")
        )

        st.subheader(
            "Feature Contribution Details"
        )

        st.dataframe(
            data,
            use_container_width=True
        )

        st.subheader(
            "Explanation Summary"
        )

        st.info(
            """
            Workload and Fatigue Score are currently
            the strongest contributors to injury risk.
            Recovery Score and Sleep Hours have
            protective effects and may help reduce
            injury probability.
            """
        )


def render():
    dashboard = (
        ExplainabilityDashboard()
    )

    dashboard.render()


if __name__ == "__main__":
    render()