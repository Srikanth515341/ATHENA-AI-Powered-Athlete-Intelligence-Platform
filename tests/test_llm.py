"""
Tests for ATHENA LLM layer.
"""

from unittest.mock import MagicMock

from src.llm.prompts import (
    PromptTemplates
)
from src.llm.chains import (
    ATHENAChains
)


def test_coach_prompt_exists():
    """
    Test coach prompt creation.
    """

    prompt = (
        PromptTemplates
        .coach_assistant_prompt()
    )

    assert isinstance(
        prompt,
        str
    )

    assert (
        "ATHENA"
        in prompt
    )


def test_injury_prompt_exists():
    """
    Test injury explanation prompt.
    """

    prompt = (
        PromptTemplates
        .injury_explanation_prompt()
    )

    assert isinstance(
        prompt,
        str
    )

    assert (
        "injury"
        in prompt.lower()
    )


def test_recommendation_prompt_exists():
    """
    Test recommendation prompt.
    """

    prompt = (
        PromptTemplates
        .recommendation_prompt()
    )

    assert isinstance(
        prompt,
        str
    )

    assert (
        "recommendations"
        in prompt.lower()
    )


def test_counterfactual_prompt_exists():
    """
    Test counterfactual prompt.
    """

    prompt = (
        PromptTemplates
        .counterfactual_prompt()
    )

    assert isinstance(
        prompt,
        str
    )


def test_causal_prompt_exists():
    """
    Test causal prompt.
    """

    prompt = (
        PromptTemplates
        .causal_analysis_prompt()
    )

    assert isinstance(
        prompt,
        str
    )

    assert (
        "causal"
        in prompt.lower()
    )


def test_all_prompts():
    """
    Test prompt registry.
    """

    prompts = (
        PromptTemplates
        .all_prompts()
    )

    assert isinstance(
        prompts,
        dict
    )

    assert (
        "coach_assistant"
        in prompts
    )

    assert (
        "recommendation"
        in prompts
    )

    assert (
        "causal_analysis"
        in prompts
    )


def test_available_chains():
    """
    Test chain registry.
    """

    chains = (
        ATHENAChains
        .get_available_chains()
    )

    assert isinstance(
        chains,
        dict
    )

    assert (
        "coach_assistant"
        in chains
    )

    assert (
        "recommendation"
        in chains
    )


def test_coach_chain_creation():
    """
    Test coach chain creation.
    """

    mock_llm = MagicMock()

    chain = (
        ATHENAChains
        .coach_assistant_chain(
            mock_llm
        )
    )

    assert chain is not None


def test_recommendation_chain_creation():
    """
    Test recommendation chain creation.
    """

    mock_llm = MagicMock()

    chain = (
        ATHENAChains
        .recommendation_chain(
            mock_llm
        )
    )

    assert chain is not None


def test_causal_chain_creation():
    """
    Test causal chain creation.
    """

    mock_llm = MagicMock()

    chain = (
        ATHENAChains
        .causal_analysis_chain(
            mock_llm
        )
    )

    assert chain is not None