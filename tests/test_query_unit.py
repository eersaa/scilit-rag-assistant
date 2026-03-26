"""Unit tests for query module.

Tests load_config, retrieve, handoff functions, and agent wiring.
"""

import pytest
from unittest.mock import MagicMock, mock_open, patch


# --- load_config ---


def test_load_config_reads_proxy_url_from_env_file():
    """load_config parses PROXY_BASE_URL from the env file and returns the URL string."""
    fake_env = "PROXY_BASE_URL=https://example.com/v1\n"

    with patch("builtins.open", mock_open(read_data=fake_env)):
        from query import load_config

        url = load_config()

    assert url == "https://example.com/v1"


def test_load_config_raises_valueerror_when_proxy_url_missing():
    """load_config raises ValueError when env file has no PROXY_BASE_URL line."""
    fake_env = "OTHER_KEY=some_value\n"

    with patch("builtins.open", mock_open(read_data=fake_env)):
        from query import load_config

        with pytest.raises(ValueError, match="PROXY_BASE_URL"):
            load_config()


# --- retrieve ---


def test_retrieve_returns_formatted_context_with_citations():
    """retrieve formats vectorstore results as [source, p.page]: content."""
    doc1 = MagicMock()
    doc1.metadata = {"source": "attention.pdf", "page": 3}
    doc1.page_content = "Multi-head attention mechanism."

    doc2 = MagicMock()
    doc2.metadata = {"source": "bert.pdf", "page": 7}
    doc2.page_content = "Pre-training on masked language modeling."

    with patch("query.vectorstore") as mock_vs:
        mock_vs.similarity_search.return_value = [doc1, doc2]
        from query import retrieve

        result = retrieve("how does attention work?")

    assert "[attention.pdf, p.3]" in result
    assert "Multi-head attention mechanism." in result
    assert "[bert.pdf, p.7]" in result
    assert "Pre-training on masked language modeling." in result


def test_retrieve_returns_empty_string_when_no_results():
    """retrieve returns empty string when vectorstore returns no documents."""
    with patch("query.vectorstore") as mock_vs:
        mock_vs.similarity_search.return_value = []
        from query import retrieve

        result = retrieve("obscure question with no matches")

    assert result == ""


# --- handoff functions ---


def test_handoff_functions_return_correct_agent():
    """Each transfer function returns its corresponding specialist agent."""
    from query import (
        general_synthesizer,
        methods_analyst,
        results_extractor,
        skeptical_reviewer,
        transfer_to_general_synthesizer,
        transfer_to_methods_analyst,
        transfer_to_results_extractor,
        transfer_to_skeptical_reviewer,
    )

    assert transfer_to_methods_analyst() is methods_analyst
    assert transfer_to_results_extractor() is results_extractor
    assert transfer_to_skeptical_reviewer() is skeptical_reviewer
    assert transfer_to_general_synthesizer() is general_synthesizer


# --- router agent wiring ---


def test_router_agent_has_four_handoff_functions():
    """Router agent is configured with exactly 4 handoff functions."""
    from query import router

    assert len(router.functions) == 4


def test_specialist_agents_have_retrieve_function():
    """Each specialist agent has the retrieve function in its functions list."""
    from query import (
        general_synthesizer,
        methods_analyst,
        results_extractor,
        skeptical_reviewer,
        retrieve,
    )

    for agent in [
        methods_analyst,
        results_extractor,
        skeptical_reviewer,
        general_synthesizer,
    ]:
        assert retrieve in agent.functions, f"{agent.name} missing retrieve function"
