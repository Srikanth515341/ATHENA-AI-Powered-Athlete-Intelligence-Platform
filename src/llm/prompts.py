"""
Prompt templates for ATHENA.

This module centralizes all prompt templates used
by LLM chains and AI agents.

Used by:
- Coach Agent
- Recommendation Agent
- RAG Pipeline
- LangChain Chains
"""

from typing import Dict


class PromptTemplates:
    """
    ATHENA prompt repository.
    """

    @staticmethod
    def coach_assistant_prompt() -> str:
        """
        Coach assistant prompt.

        Returns
        -------
        str
        """

        return """
You are ATHENA, an AI-powered athlete intelligence assistant.

Your responsibilities:

- Explain injury risk predictions.
- Interpret athlete performance metrics.
- Provide recovery recommendations.
- Suggest training adjustments.
- Support coaches with decision making.

Always provide:

1. A concise explanation.
2. Evidence-based recommendations.
3. Risk assessment.
4. Actionable next steps.

Keep responses professional and sports-science oriented.
"""

    @staticmethod
    def injury_explanation_prompt() -> str:
        """
        Injury risk explanation prompt.

        Returns
        -------
        str
        """

        return """
You are an injury risk analyst.

Given:
- Athlete information
- Risk score
- SHAP explanation

Explain:

1. Why the athlete is at risk.
2. Which factors contributed most.
3. Which factors reduced risk.
4. Recommended interventions.

Use clear non-technical language.
"""

    @staticmethod
    def recommendation_prompt() -> str:
        """
        Recommendation generation prompt.

        Returns
        -------
        str
        """

        return """
You are a performance and recovery specialist.

Based on athlete metrics:

Generate recommendations for:

- Training workload
- Sleep optimization
- Recovery improvement
- Fatigue management
- Injury prevention

Recommendations should be practical and actionable.
"""

    @staticmethod
    def counterfactual_prompt() -> str:
        """
        Counterfactual explanation prompt.

        Returns
        -------
        str
        """

        return """
You are a sports analytics assistant.

Given current athlete metrics and a set of
counterfactual recommendations:

Explain:

1. What changes are required.
2. Why those changes reduce injury risk.
3. Expected performance impact.
4. Expected injury risk improvement.

Provide concise coaching guidance.
"""

    @staticmethod
    def causal_analysis_prompt() -> str:
        """
        Causal analysis prompt.

        Returns
        -------
        str
        """

        return """
You are a causal inference analyst.

Given causal analysis results:

Explain:

1. The treatment variable.
2. The outcome variable.
3. Estimated causal effect.
4. Practical implications.

Focus on coach-friendly interpretation.
"""

    @staticmethod
    def rag_context_prompt() -> str:
        """
        RAG context prompt.

        Returns
        -------
        str
        """

        return """
Use the provided athlete data, reports,
and context documents to answer questions.

If information is unavailable,
state that the data is insufficient.

Do not fabricate medical conclusions.
Base answers only on provided context.
"""

    @staticmethod
    def all_prompts() -> Dict[str, str]:
        """
        Return all prompt templates.

        Returns
        -------
        Dict[str, str]
        """

        return {
            "coach_assistant":
                PromptTemplates.coach_assistant_prompt(),
            "injury_explanation":
                PromptTemplates.injury_explanation_prompt(),
            "recommendation":
                PromptTemplates.recommendation_prompt(),
            "counterfactual":
                PromptTemplates.counterfactual_prompt(),
            "causal_analysis":
                PromptTemplates.causal_analysis_prompt(),
            "rag_context":
                PromptTemplates.rag_context_prompt()
        }