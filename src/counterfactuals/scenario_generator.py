"""
Counterfactual Scenario Generator for ATHENA.

This module converts counterfactual outputs into
easy-to-understand coaching recommendations.

Example
-------
Current Risk: 78%

Recommended Changes:
- Reduce workload by 12%
- Improve sleep by 1.2 hours
- Increase recovery score by 10 points

Expected Risk: 42%

Used by:
- Dashboard
- Coach Assistant
- Recommendation Engine
"""

from typing import Dict
from typing import List

import pandas as pd


class ScenarioGenerator:
    """
    Human-readable counterfactual scenario generator.
    """

    @staticmethod
    def generate_scenarios(
        current_data: pd.DataFrame,
        counterfactual_data: pd.DataFrame
    ) -> List[Dict]:
        """
        Compare current athlete state with
        generated counterfactuals.

        Parameters
        ----------
        current_data : pd.DataFrame

        counterfactual_data : pd.DataFrame

        Returns
        -------
        List[Dict]
        """

        current_record = (
            current_data.iloc[0]
        )

        scenarios = []

        for index, row in (
            counterfactual_data.iterrows()
        ):

            changes = []

            for column in (
                counterfactual_data.columns
            ):

                if column not in current_record.index:
                    continue

                current_value = (
                    current_record[column]
                )

                new_value = row[column]

                if pd.isna(current_value):
                    continue

                if pd.isna(new_value):
                    continue

                if current_value != new_value:

                    change = {
                        "feature": column,
                        "current_value": (
                            float(current_value)
                            if isinstance(
                                current_value,
                                (int, float)
                            )
                            else str(
                                current_value
                            )
                        ),
                        "recommended_value": (
                            float(new_value)
                            if isinstance(
                                new_value,
                                (int, float)
                            )
                            else str(
                                new_value
                            )
                        )
                    }

                    changes.append(change)

            scenarios.append(
                {
                    "scenario_id":
                        index + 1,
                    "required_changes":
                        changes
                }
            )

        return scenarios

    @staticmethod
    def generate_recommendations(
        scenarios: List[Dict]
    ) -> List[Dict]:
        """
        Convert scenarios into coaching actions.

        Parameters
        ----------
        scenarios : List[Dict]

        Returns
        -------
        List[Dict]
        """

        recommendations = []

        for scenario in scenarios:

            actions = []

            for item in (
                scenario["required_changes"]
            ):

                actions.append(
                    (
                        f"Change "
                        f"{item['feature']} "
                        f"from "
                        f"{item['current_value']} "
                        f"to "
                        f"{item['recommended_value']}"
                    )
                )

            recommendations.append(
                {
                    "scenario_id":
                        scenario["scenario_id"],
                    "actions":
                        actions
                }
            )

        return recommendations

    @staticmethod
    def summary(
        scenarios: List[Dict]
    ) -> Dict:
        """
        Generate counterfactual summary.

        Parameters
        ----------
        scenarios : List[Dict]

        Returns
        -------
        Dict
        """

        total_changes = sum(
            len(
                scenario[
                    "required_changes"
                ]
            )
            for scenario in scenarios
        )

        return {
            "scenario_count":
                len(scenarios),
            "total_recommended_changes":
                total_changes
        }