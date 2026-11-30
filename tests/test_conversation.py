
from types import SimpleNamespace
from unittest.mock import patch

from src.agents.conversation import (
    create_conversation_state,
    build_conversation_context,
    run_conversational_analytics,
)


def test_create_conversation_state():
    state = create_conversation_state("test-conversation", "customer_churn")

    assert state["conversation_id"] == "test-conversation"
    assert state["dataset_id"] == "customer_churn"
    assert state["turns"] == []


def test_empty_conversation_context():
    state = create_conversation_state("test")
    assert build_conversation_context(state) == ""


def test_conversation_context_contains_previous_question():
    state = create_conversation_state("test")
    state["turns"].append({
        "question": "Find the correlation between Age and Churn.",
        "plan": {"objective": "Calculate correlation"},
        "execution_report": {"status": "success"},
        "explanation": {"summary": "A correlation was calculated."},
    })

    context = build_conversation_context(state)

    assert "Age and Churn" in context
    assert "Calculate correlation" in context
    assert "status" in context


def test_history_limit():
    state = create_conversation_state("test")

    for index in range(7):
        state["turns"].append({
            "question": f"Question {index}",
            "plan": {},
            "execution_report": {},
            "explanation": {},
        })

    context = build_conversation_context(state, max_history_turns=2)

    assert "Question 5" in context
    assert "Question 6" in context
    assert "Question 0" not in context


def test_invalid_conversation_id():
    try:
        create_conversation_state("")
        assert False
    except ValueError:
        pass


def test_invalid_history_limit():
    state = create_conversation_state("test")

    try:
        build_conversation_context(state, max_history_turns=-1)
        assert False
    except ValueError:
        pass


@patch("src.agents.conversation.generate_analysis_explanation")
@patch("src.agents.conversation.route_analytics_question")
def test_successful_conversation_turn(mock_router, mock_explainer):
    execution_report = {
        "status": "success",
        "results": [{"tool": "correlation_test", "result": {"correlation": 0.6}}],
    }

    mock_router.return_value = {
        "plan": {"objective": "Calculate correlation"},
        "execution_report": execution_report,
    }

    mock_explainer.return_value = SimpleNamespace(
        model_dump=lambda: {
            "status": "success",
            "summary": "A positive correlation was found.",
            "findings": [],
            "limitations": [],
            "tools_used": ["correlation_test"],
        }
    )

    state = create_conversation_state("test", "customer_churn")

    result = run_conversational_analytics(
        llm=object(),
        question="Find the correlation between Age and Churn.",
        dataset_profile={"columns": ["Age", "Churn"]},
        tools=[object()],
        conversation_state=state,
    )

    assert result["execution_report"]["status"] == "success"
    assert len(result["conversation_state"]["turns"]) == 1
    assert result["explanation"]["status"] == "success"
    mock_router.assert_called_once()
    mock_explainer.assert_called_once()


@patch("src.agents.conversation.generate_analysis_explanation")
@patch("src.agents.conversation.route_analytics_question")
def test_follow_up_receives_previous_context(mock_router, mock_explainer):
    execution_report = {"status": "success", "results": []}

    mock_router.return_value = {
        "plan": {"objective": "Compare groups"},
        "execution_report": execution_report,
    }

    mock_explainer.return_value = SimpleNamespace(
        model_dump=lambda: {
            "status": "success",
            "summary": "Comparison completed.",
            "findings": [],
            "limitations": [],
            "tools_used": [],
        }
    )

    state = create_conversation_state("test")
    state["turns"].append({
        "question": "Find the correlation between Age and Churn.",
        "plan": {"objective": "Calculate correlation"},
        "execution_report": {"status": "success", "results": [{"correlation": 0.6}]},
        "explanation": {"summary": "A positive correlation was found."},
    })

    run_conversational_analytics(
        llm=object(),
        question="Now compare the two groups.",
        dataset_profile={"columns": ["Age", "Churn"]},
        tools=[object()],
        conversation_state=state,
    )

    router_context = mock_router.call_args.kwargs["retrieved_context"]

    assert "Age and Churn" in router_context
    assert "positive correlation" in router_context
    assert "Now compare the two groups." not in router_context


@patch("src.agents.conversation.generate_analysis_explanation")
@patch("src.agents.conversation.route_analytics_question")
def test_conversation_state_is_preserved(mock_router, mock_explainer):
    mock_router.return_value = {
        "plan": {},
        "execution_report": {"status": "success", "results": []},
    }

    mock_explainer.return_value = SimpleNamespace(
        model_dump=lambda: {
            "status": "success",
            "summary": "Completed.",
            "findings": [],
            "limitations": [],
            "tools_used": [],
        }
    )

    state = create_conversation_state("test")
    state["turns"].append({
        "question": "Previous question",
        "plan": {},
        "execution_report": {},
        "explanation": {},
    })

    result = run_conversational_analytics(
        llm=object(),
        question="Next question",
        dataset_profile={},
        tools=[object()],
        conversation_state=state,
    )

    assert len(state["turns"]) == 1
    assert len(result["conversation_state"]["turns"]) == 2


@patch("src.agents.conversation.generate_analysis_explanation")
@patch("src.agents.conversation.route_analytics_question")
def test_router_failure_does_not_append_turn(mock_router, mock_explainer):
    mock_router.side_effect = RuntimeError("Planner failed")

    state = create_conversation_state("test")

    try:
        run_conversational_analytics(
            llm=object(),
            question="Analyse the dataset.",
            dataset_profile={},
            tools=[object()],
            conversation_state=state,
        )
        assert False
    except RuntimeError:
        pass

    assert len(state["turns"]) == 0
    mock_explainer.assert_not_called()


def test_empty_question_rejected():
    try:
        run_conversational_analytics(
            llm=object(),
            question=" ",
            dataset_profile={},
            tools=[object()],
        )
        assert False
    except ValueError:
        pass


def test_missing_llm_rejected():
    try:
        run_conversational_analytics(
            llm=None,
            question="Analyse the dataset.",
            dataset_profile={},
            tools=[object()],
        )
        assert False
    except ValueError:
        pass


def test_empty_tools_rejected():
    try:
        run_conversational_analytics(
            llm=object(),
            question="Analyse the dataset.",
            dataset_profile={},
            tools=[],
        )
        assert False
    except ValueError:
        pass


def test_invalid_router_execution_report_rejected():
    with patch(
        "src.agents.conversation.route_analytics_question",
        return_value={"plan": {}, "execution_report": None},
    ):
        try:
            run_conversational_analytics(
                llm=object(),
                question="Analyse the dataset.",
                dataset_profile={},
                tools=[object()],
            )
            assert False
        except ValueError:
            pass


if __name__ == "__main__":
    tests = [
        test_create_conversation_state,
        test_empty_conversation_context,
        test_conversation_context_contains_previous_question,
        test_history_limit,
        test_invalid_conversation_id,
        test_invalid_history_limit,
        test_successful_conversation_turn,
        test_follow_up_receives_previous_context,
        test_conversation_state_is_preserved,
        test_router_failure_does_not_append_turn,
        test_empty_question_rejected,
        test_missing_llm_rejected,
        test_empty_tools_rejected,
        test_invalid_router_execution_report_rejected,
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

    print("\n========== CONVERSATION TEST SUMMARY ==========")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")
    print(f"Total:  {len(tests)}")
