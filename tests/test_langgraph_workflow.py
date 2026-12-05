
"""Tests for the current integrated LangGraph analytics workflow."""

import pytest

from src.agents.workflow import create_analytics_graph, make_serializable


class DummyVectorStore:
    """Placeholder vector store for graph-construction tests."""


def test_create_analytics_graph_compiles():
    graph = create_analytics_graph(
        llm=object(),
        vector_store=DummyVectorStore(),
    )

    assert graph is not None
    assert graph.get_graph() is not None


def test_graph_contains_expected_workflow_nodes():
    graph = create_analytics_graph(
        llm=object(),
        vector_store=DummyVectorStore(),
    )

    nodes = set(graph.get_graph().nodes)

    expected_nodes = {
        "load_dataset",
        "profile_dataset",
        "retrieve_context",
        "execute_analysis",
        "explain_results",
        "finalize_response",
    }

    assert expected_nodes.issubset(nodes)


def test_workflow_requires_llm():
    with pytest.raises(ValueError, match="LLM instance is required"):
        create_analytics_graph(
            llm=None,
            vector_store=DummyVectorStore(),
        )


@pytest.mark.parametrize("top_k", [0, -1, 1.5, True, "4"])
def test_workflow_rejects_invalid_top_k(top_k):
    with pytest.raises(ValueError, match="top_k"):
        create_analytics_graph(
            llm=object(),
            vector_store=DummyVectorStore(),
            top_k=top_k,
        )


def test_make_serializable_handles_numpy_values():
    import numpy as np

    result = make_serializable({
        "number": np.int64(10),
        "array": np.array([1, 2, 3]),
    })

    assert result == {
        "number": 10,
        "array": [1, 2, 3],
    }
