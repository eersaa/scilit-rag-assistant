"""Unit tests for query module.

Tests load_config, retrieve, handoff functions, and agent wiring.
"""

import pytest
from unittest.mock import MagicMock, patch


# --- load_config ---


def test_load_config_reads_proxy_url_from_env(monkeypatch):
    """load_config returns PROXY_BASE_URL from environment."""
    monkeypatch.setenv("PROXY_BASE_URL", "https://example.com/v1")

    with patch("query.load_dotenv"):
        from query import load_config

        assert load_config() == "https://example.com/v1"


def test_load_config_raises_valueerror_when_proxy_url_missing(monkeypatch):
    """load_config raises ValueError when PROXY_BASE_URL not set."""
    monkeypatch.delenv("PROXY_BASE_URL", raising=False)

    with patch("query.load_dotenv"):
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


def test_retrieve_returns_warning_when_vectorstore_empty():
    """retrieve returns warning string when vectorstore is _EmptyVectorstore."""
    from query import _EmptyVectorstore, retrieve

    with patch("query.vectorstore", _EmptyVectorstore()):
        result = retrieve("any question")

    assert "no indexed documents" in result.lower()


def test_retrieve_formats_citation_with_title_when_available():
    """retrieve uses document title (not filename) in citation when title is available."""
    doc = MagicMock()
    doc.metadata = {
        "source": "2024_smith.pdf",
        "title": "Attention Is All You Need",
        "page": 3,
    }
    doc.page_content = "Multi-head attention mechanism."

    with patch("query.vectorstore") as mock_vs:
        mock_vs.similarity_search.return_value = [doc]
        from query import retrieve

        result = retrieve("how does attention work?")

    assert "[Attention Is All You Need, p.3]" in result
    assert "2024_smith.pdf" not in result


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
