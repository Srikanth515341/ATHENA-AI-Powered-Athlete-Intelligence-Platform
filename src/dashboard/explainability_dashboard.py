"""
Explainability Dashboard for ATHENA.

This page visualizes:

- Global Feature Importance
- Athlete-Level Explanations
- Top Risk Factors
- SHAP-Based Insights

Used by:
- Streamlit Dashboard
"""

import pandas as pd
import streamlit as st

from src.ml.predict import Predictor
from src.explainability.shap_explainer import (
    SHAPExplainer
)


class ExplainabilityDashboard:
    """
    Explainability dashboard page.
    """

    def __init__(
        self,
        model_name: str = "lightgbm"
    ):
        self.predictor = Predictor(
            model_name=model_name
        )

    def render(self):
        """
        Render explainability dashboard.
        """

        st.title(
            "Explainable AI Dashboard"
        )

        st.markdown(
            """
            Analyze prediction drivers and
            feature contributions for athletes.
            """
        )

        uploaded_file = st.file_uploader(
            "Upload Athlete Feature Dataset",
            type=["csv"]
        )

        if uploaded_file is None:
            st.info(
                "Upload a CSV file to continue."
            )
            return

        try:

            dataframe = pd.read_csv(
                uploaded_file
            )

            st.subheader(
                "Dataset Preview"
            )

            st.dataframe(
                dataframe.head(),
                use_container_width=True
            )

            if st.button(
                "Generate Explainability Report"
            ):

                model_wrapper = (
                    self.predictor.model
                )

                explainer = (
                    SHAPExplainer(
                        model=model_wrapper
                    )
                )

                explainer.initialize_explainer(
                    dataframe
                )

                shap_values = (
                    explainer
                    .calculate_shap_values(
                        dataframe
                    )
                )

                importance = (
                    explainer
                    .global_feature_importance(
                        shap_values,
                        dataframe.columns.tolist()
                    )
                )

                st.success(
                    "Explainability analysis completed."
                )

                st.subheader(
                    "Top Feature Importance"
                )

                importance_df = (
                    pd.DataFrame(
                        {
                            "Feature":
                                list(
                                    importance.keys()
                                ),
                            "Importance":
                                list(
                                    importance.values()
                                )
                        }
                    )
                )

                st.dataframe(
                    importance_df.head(20),
                    use_container_width=True
                )

                st.subheader(
                    "Top 10 Risk Drivers"
                )

                st.bar_chart(
                    importance_df
                    .head(10)
                    .set_index(
                        "Feature"
                    )
                )

        except Exception as error:

            st.error(
                f"Explainability failed: {error}"
            )


def render():
    """
    Streamlit page entry.
    """

    page = ExplainabilityDashboard()

    page.render()


if __name__ == "__main__":
    render()