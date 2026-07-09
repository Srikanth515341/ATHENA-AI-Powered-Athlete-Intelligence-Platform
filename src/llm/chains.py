"""
LangChain Chains for ATHENA.

This module builds reusable LLM chains used by:

- Coach Assistant
- Explainability Agent
- Recommendation Agent
- Causal Analysis Assistant

Used by:
- RAG Pipeline
- Agent Pipeline
"""

try:
    from langchain_core.prompts import PromptTemplate
    from langchain.chains import LLMChain
except ImportError:  # pragma: no cover - compatibility fallback
    try:
        from langchain_core.prompts import PromptTemplate
    except ImportError:  # pragma: no cover
        from langchain.prompts import PromptTemplate

    try:
        from langchain.chains import LLMChain
    except ImportError:  # pragma: no cover
        try:
            from langchain.chains.llm import LLMChain
        except ImportError:  # pragma: no cover
            class LLMChain:  # type: ignore[override]
                def __init__(self, *args, **kwargs):
                    self.args = args
                    self.kwargs = kwargs

                def run(self, *args, **kwargs):
                    return ""

from src.llm.prompts import PromptTemplates


class ATHENAChains:
    """
    Factory class for ATHENA LangChain chains.
    """

    @staticmethod
    def coach_assistant_chain(
        llm
    ) -> LLMChain:
        """
        Coach assistant chain.

        Parameters
        ----------
        llm

        Returns
        -------
        LLMChain
        """

        prompt = PromptTemplate(
            input_variables=[
                "context",
                "question"
            ],
            template=(
                PromptTemplates
                .coach_assistant_prompt()
                +
                """

Context:
{context}

Question:
{question}

Answer:
"""
            )
        )

        return LLMChain(
            llm=llm,
            prompt=prompt
        )

    @staticmethod
    def injury_explanation_chain(
        llm
    ) -> LLMChain:
        """
        Injury explanation chain.

        Parameters
        ----------
        llm

        Returns
        -------
        LLMChain
        """

        prompt = PromptTemplate(
            input_variables=[
                "risk_score",
                "explanation"
            ],
            template=(
                PromptTemplates
                .injury_explanation_prompt()
                +
                """

Risk Score:
{risk_score}

Explanation:
{explanation}

Response:
"""
            )
        )

        return LLMChain(
            llm=llm,
            prompt=prompt
        )

    @staticmethod
    def recommendation_chain(
        llm
    ) -> LLMChain:
        """
        Recommendation generation chain.

        Parameters
        ----------
        llm

        Returns
        -------
        LLMChain
        """

        prompt = PromptTemplate(
            input_variables=[
                "athlete_data"
            ],
            template=(
                PromptTemplates
                .recommendation_prompt()
                +
                """

Athlete Data:
{athlete_data}

Recommendations:
"""
            )
        )

        return LLMChain(
            llm=llm,
            prompt=prompt
        )

    @staticmethod
    def counterfactual_chain(
        llm
    ) -> LLMChain:
        """
        Counterfactual explanation chain.

        Parameters
        ----------
        llm

        Returns
        -------
        LLMChain
        """

        prompt = PromptTemplate(
            input_variables=[
                "counterfactual_results"
            ],
            template=(
                PromptTemplates
                .counterfactual_prompt()
                +
                """

Counterfactual Results:
{counterfactual_results}

Response:
"""
            )
        )

        return LLMChain(
            llm=llm,
            prompt=prompt
        )

    @staticmethod
    def causal_analysis_chain(
        llm
    ) -> LLMChain:
        """
        Causal analysis interpretation chain.

        Parameters
        ----------
        llm

        Returns
        -------
        LLMChain
        """

        prompt = PromptTemplate(
            input_variables=[
                "causal_report"
            ],
            template=(
                PromptTemplates
                .causal_analysis_prompt()
                +
                """

Causal Report:
{causal_report}

Interpretation:
"""
            )
        )

        return LLMChain(
            llm=llm,
            prompt=prompt
        )

    @staticmethod
    def get_available_chains() -> dict:
        """
        Return available chain names.

        Returns
        -------
        dict
        """

        return {
            "coach_assistant":
                "Coach assistant chain",
            "injury_explanation":
                "Injury explanation chain",
            "recommendation":
                "Recommendation chain",
            "counterfactual":
                "Counterfactual analysis chain",
            "causal_analysis":
                "Causal analysis chain"
        }