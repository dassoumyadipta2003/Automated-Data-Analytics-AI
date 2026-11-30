
"""Integration tests for the complete LangGraph analytics workflow."""

import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
from langchain_core.documents import Document

from src.agents.workflow import create_analytics_graph
from src.agents.state import create_initial_state


class FakeVectorStore:
    def __init__(self):
        self.documents = []

    def add_documents(self, documents):
        self.documents.extend(documents)
        return [f"doc-{i}" for i in range(len(documents))]


def fake_explanation():
    return SimpleNamespace(
        model_dump=lambda: {
            "status": "success",
            "summary": "A positive correlation was identified.",
            "findings": [
                {
                    "finding": "Age and Churn are positively correlated.",
                    "evidence": "Correlation coefficient: 0.65",
                }
            ],
            "limitations": ["Correlation does not establish causation."],
            "tools_used": ["correlation_test"],
        }
    )


def fake_routing_result():
    report = {
        "objective": "Analyze Age and Churn",
        "status": "success",
        "total_steps": 1,
        "successful_steps": 1,
        "failed_steps": 0,
        "rejected_steps": 0,
        "approval_required_steps": 0,
        "executed_tools": ["correlation_test"],
        "results": [
            {
                "tool_name": "correlation_test",
                "status": "success",
                "result": {"correlation": 0.65},
            }
        ],
    }

    return {
        "question": "Find the correlation between Age and Churn.",
        "plan": {
            "objective": "Analyze Age and Churn",
            "steps": [
                {
                    "tool_name": "correlation_test",
                    "arguments": {
                        "column_x": "Age",
                        "column_y": "Churn",
                    },
                }
            ],
        },
        "routing_status": "completed",
        "execution_report": report,
    }


def setup_mocks():
    """Create reusable mocks for the graph integration test."""

    dataframe = pd.DataFrame({
        "Age": [20, 30, 40, 50],
        "Churn": [0, 0, 1, 1],
    })

    profile = {
        "rows": 4,
        "columns": 2,
        "column_names": ["Age", "Churn"],
    }

    documents = [
        Document(
            page_content="Age is a numeric column.",
            metadata={
                "dataset_id": "customer_churn",
                "source": "customer_churn.csv",
            },
        )
    ]

    return dataframe, profile, documents


@patch("src.agents.workflow.generate_analysis_explanation")
@patch("src.agents.workflow.route_analytics_question")
@patch("src.agents.workflow.format_retrieved_context")
@patch("src.agents.workflow.retrieve_relevant_documents")
@patch("src.agents.workflow.process_documents")
@patch("src.agents.workflow.create_dataset_documents")
@patch("src.agents.workflow.profile_dataset")
@patch("src.agents.workflow.load_dataset")
def test_complete_workflow(
    mock_load,
    mock_profile,
    mock_create_docs,
    mock_process_docs,
    mock_retrieve,
    mock_format,
    mock_router,
    mock_explainer,
):
    dataframe, profile, documents = setup_mocks()

    mock_load.return_value = dataframe
    mock_profile.return_value = profile
    mock_create_docs.return_value = documents
    mock_process_docs.return_value = documents
    mock_retrieve.return_value = documents
    mock_format.return_value = "Retrieved dataset documentation."
    mock_router.return_value = fake_routing_result()
    mock_explainer.return_value = fake_explanation()

    vector_store = FakeVectorStore()

    graph = create_analytics_graph(
        llm=object(),
        vector_store=vector_store,
    )

    with tempfile.TemporaryDirectory() as directory:
        dataset_path = Path(directory) / "customer_churn.csv"
        dataframe.to_csv(dataset_path, index=False)

        initial_state = create_initial_state(
            user_question="Find the correlation between Age and Churn.",
            dataset_path=str(dataset_path),
            conversation_id="integration-test",
        )

        result = graph.invoke(
            initial_state,
            config={
                "configurable": {
                    "thread_id": "integration-test",
                }
            },
        )

    assert result["analysis_status"] == "success"
    assert result["dataset_profile"] == profile
    assert result["retrieved_context"] == "Retrieved dataset documentation."
    assert result["execution_report"]["status"] == "success"
    assert result["explanation"]["status"] == "success"
    assert "positive correlation" in result["final_response"].lower()

    mock_load.assert_called_once()
    mock_profile.assert_called_once()
    mock_router.assert_called_once()
    mock_explainer.assert_called_once()

    assert len(vector_store.documents) > 0


@patch("src.agents.workflow.generate_analysis_explanation")
@patch("src.agents.workflow.route_analytics_question")
@patch("src.agents.workflow.format_retrieved_context")
@patch("src.agents.workflow.retrieve_relevant_documents")
@patch("src.agents.workflow.process_documents")
@patch("src.agents.workflow.create_dataset_documents")
@patch("src.agents.workflow.profile_dataset")
@patch("src.agents.workflow.load_dataset")
def test_cleaning_approval_is_forwarded(
    mock_load,
    mock_profile,
    mock_create_docs,
    mock_process_docs,
    mock_retrieve,
    mock_format,
    mock_router,
    mock_explainer,
):
    dataframe, profile, documents = setup_mocks()

    mock_load.return_value = dataframe
    mock_profile.return_value = profile
    mock_create_docs.return_value = documents
    mock_process_docs.return_value = documents
    mock_retrieve.return_value = documents
    mock_format.return_value = "Dataset context."
    mock_router.return_value = fake_routing_result()
    mock_explainer.return_value = fake_explanation()

    graph = create_analytics_graph(
        llm=object(),
        vector_store=FakeVectorStore(),
    )

    with tempfile.TemporaryDirectory() as directory:
        dataset_path = Path(directory) / "customer_churn.csv"
        dataframe.to_csv(dataset_path, index=False)

        state = create_initial_state(
            user_question="Analyze the dataset.",
            dataset_path=str(dataset_path),
            approved_mutating_tools=["impute_missing_values"],
        )

        graph.invoke(
            state,
            config={"configurable": {"thread_id": "approval-test"}},
        )

    approved = mock_router.call_args.kwargs["approved_mutating_tools"]

    assert approved == {"impute_missing_values"}


@patch("src.agents.workflow.generate_analysis_explanation")
@patch("src.agents.workflow.route_analytics_question")
@patch("src.agents.workflow.format_retrieved_context")
@patch("src.agents.workflow.retrieve_relevant_documents")
@patch("src.agents.workflow.process_documents")
@patch("src.agents.workflow.create_dataset_documents")
@patch("src.agents.workflow.profile_dataset")
@patch("src.agents.workflow.load_dataset")
def test_conversation_checkpointing(
    mock_load,
    mock_profile,
    mock_create_docs,
    mock_process_docs,
    mock_retrieve,
    mock_format,
    mock_router,
    mock_explainer,
):
    dataframe, profile, documents = setup_mocks()

    mock_load.return_value = dataframe
    mock_profile.return_value = profile
    mock_create_docs.return_value = documents
    mock_process_docs.return_value = documents
    mock_retrieve.return_value = documents
    mock_format.return_value = "Dataset context."
    mock_router.return_value = fake_routing_result()
    mock_explainer.return_value = fake_explanation()

    graph = create_analytics_graph(
        llm=object(),
        vector_store=FakeVectorStore(),
    )

    with tempfile.TemporaryDirectory() as directory:
        dataset_path = Path(directory) / "customer_churn.csv"
        dataframe.to_csv(dataset_path, index=False)

        config = {
            "configurable": {
                "thread_id": "persistent-conversation",
            }
        }

        first_state = create_initial_state(
            user_question="Find the correlation between Age and Churn.",
            dataset_path=str(dataset_path),
        )

        first_result = graph.invoke(first_state, config=config)

        second_result = graph.invoke(
            {
                "user_question": "Now explain the previous result.",
            },
            config=config,
        )

    assert len(first_result["messages"]) >= 2
    assert len(second_result["messages"]) > len(first_result["messages"])


def test_invalid_llm_rejected():
    try:
        create_analytics_graph(llm=None)
        assert False, "Expected ValueError"
    except ValueError:
        pass


def test_invalid_top_k_rejected():
    try:
        create_analytics_graph(
            llm=object(),
            top_k=0,
        )
        assert False, "Expected ValueError"
    except ValueError:
        pass


if __name__ == "__main__":
    tests = [
        test_complete_workflow,
        test_cleaning_approval_is_forwarded,
        test_conversation_checkpointing,
        test_invalid_llm_rejected,
        test_invalid_top_k_rejected,
    ]

    passed = 0
    failed = 0

    for test in tests:
        try:
            test()
            print(f"PASS: {test.__name__}")
            passed += 1
        except Exception as error:
            print(f"FAIL: {test.__name__} -> {error}")
            failed += 1

    print("\n========== WORKFLOW INTEGRATION SUMMARY ==========")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")
    print(f"Total:  {len(tests)}")
