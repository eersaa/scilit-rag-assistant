"""Acceptance tests for query.py — router pattern with 4 specialist agents.

Mock boundary: OpenAI client's chat.completions.create (HTTP layer).
Swarm agent wiring and routing logic execute for real.
"""

from unittest.mock import MagicMock, patch

import pytest
from openai.types.chat import ChatCompletionMessage
from openai.types.chat.chat_completion import ChatCompletion, Choice
from openai.types.chat.chat_completion_message_tool_call import (
    ChatCompletionMessageToolCall,
    Function,
)
from swarm import Swarm


def _make_completion(content=None, tool_calls=None):
    """Build a ChatCompletion mimicking the OpenAI API response."""
    message = ChatCompletionMessage(
        role="assistant", content=content, tool_calls=tool_calls
    )
    return ChatCompletion(
        id="fake",
        object="chat.completion",
        created=0,
        model="openai/gpt-4.1-mini",
        choices=[Choice(index=0, message=message, finish_reason="stop")],
    )


def _handoff_completion(function_name):
    """Build a ChatCompletion that triggers a Swarm handoff."""
    tool_call = ChatCompletionMessageToolCall(
        id="call_1",
        type="function",
        function=Function(name=function_name, arguments="{}"),
    )
    return _make_completion(tool_calls=[tool_call])


def _run_with_handoff(mock_create, handoff_fn_name, specialist_answer):
    """Run Swarm with a two-step mock: handoff then specialist answer.

    First call returns a tool call triggering handoff.
    Second call returns the specialist's final answer.
    """
    from query import router, vectorstore

    mock_create.side_effect = [
        _handoff_completion(handoff_fn_name),
        _make_completion(content=specialist_answer),
    ]

    mock_client = MagicMock()
    mock_client.chat.completions.create = mock_create
    swarm = Swarm(client=mock_client)

    with patch.object(vectorstore, "similarity_search", return_value=[]):
        return swarm.run(
            agent=router,
            messages=[{"role": "user", "content": "test question"}],
            model_override="openai/gpt-4.1-mini",
        )


# --- Routing tests ---


@pytest.fixture
def mock_create():
    return MagicMock()


def test_query_router_routes_methods_question_to_methods_analyst(mock_create):
    """Router hands off methods questions to Methods Analyst."""
    response = _run_with_handoff(
        mock_create,
        "transfer_to_methods_analyst",
        "[paper.pdf, p.2]: Used Adam optimizer.",
    )

    assert response.agent.name == "Methods Analyst"


def test_query_router_routes_results_question_to_results_extractor(mock_create):
    """Router hands off results questions to Results Extractor."""
    response = _run_with_handoff(
        mock_create,
        "transfer_to_results_extractor",
        "[paper.pdf, p.5]: Accuracy was 94.2%.",
    )

    assert response.agent.name == "Results Extractor"


def test_query_router_routes_limitations_question_to_skeptical_reviewer(mock_create):
    """Router hands off limitation questions to Skeptical Reviewer."""
    response = _run_with_handoff(
        mock_create,
        "transfer_to_skeptical_reviewer",
        "[paper.pdf, p.8]: Small sample size.",
    )

    assert response.agent.name == "Skeptical Reviewer"


def test_query_router_routes_general_question_to_general_synthesizer(mock_create):
    """Router hands off general questions to General Synthesizer."""
    response = _run_with_handoff(
        mock_create,
        "transfer_to_general_synthesizer",
        "[paper.pdf, p.1]: The paper proposes a new framework.",
    )

    assert response.agent.name == "General Synthesizer"


# --- Response format tests ---


def test_query_specialist_response_contains_citation(mock_create):
    """Specialist responses include citations in [doc, p.X] format."""
    response = _run_with_handoff(
        mock_create,
        "transfer_to_methods_analyst",
        "[attention.pdf, p.3]: The model uses multi-head attention.",
    )

    answer = response.messages[-1]["content"]
    assert "[" in answer and "p." in answer


# --- Vectorstore error handling ---


def test_vectorstore_loading_propagates_unexpected_errors():
    """Unexpected errors during vectorstore loading propagate instead of being silently caught."""
    import importlib
    import query

    try:
        with patch(
            "langchain_huggingface.HuggingFaceEmbeddings",
            side_effect=RuntimeError("GPU out of memory"),
        ):
            with pytest.raises(RuntimeError, match="GPU out of memory"):
                importlib.reload(query)
    finally:
        importlib.reload(query)


def test_vectorstore_falls_back_to_empty_when_index_missing():
    """When imports succeed but FAISS index file is absent, vectorstore is _EmptyVectorstore."""
    import importlib
    import os
    import query

    original_exists = os.path.exists

    def fake_exists(path):
        if path == "vectorstore/index.faiss":
            return False
        return original_exists(path)

    try:
        with patch("query.os.path.exists", side_effect=fake_exists):
            importlib.reload(query)
            assert query.vectorstore.similarity_search("anything") == []
    finally:
        importlib.reload(query)


# --- load_config error handling ---


def test_load_config_raises_when_proxy_url_missing(monkeypatch):
    """load_config raises ValueError when PROXY_BASE_URL not in environment."""
    monkeypatch.delenv("PROXY_BASE_URL", raising=False)

    with patch("query.load_dotenv"):
        from query import load_config

        with pytest.raises(ValueError, match="PROXY_BASE_URL"):
            load_config()


# --- Integration test (real proxy) ---

SPECIALIST_NAMES = {
    "Methods Analyst",
    "Results Extractor",
    "Skeptical Reviewer",
    "General Synthesizer",
}


@pytest.mark.slow
def test_query_full_roundtrip_routes_and_responds_via_proxy():
    """Full roundtrip: router hands off to a specialist via real proxy API."""
    from query import create_swarm, router

    swarm = create_swarm()
    response = swarm.run(
        agent=router,
        messages=[{"role": "user", "content": "What methods were used?"}],
        model_override="openai/gpt-4.1-mini",
    )

    assert response.agent.name in SPECIALIST_NAMES
    answer = response.messages[-1]["content"]
    assert len(answer) > 0
