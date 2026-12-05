
from unittest.mock import patch

from src.agents.schemas import AnalyticsPlan
from src.agents.tool_router import route_analytics_question
from src.agents.result_explainer import generate_analysis_explanation


def create_missing_variable_plan():
    return AnalyticsPlan(
        status="needs_clarification",
        objective="Check customer satisfaction and churn",
        steps=[],
        explanation=(
            "Customer Satisfaction is not available "
            "as a column in this dataset."
        ),
    )


@patch("src.agents.tool_router.execute_analytics_plan")
@patch("src.agents.tool_router.build_tool_registry")
@patch("src.agents.tool_router.convert_question_to_plan")
def test_missing_variable_does_not_execute_tools(
    mock_planner,
    mock_registry,
    mock_execute,
):
    mock_planner.return_value = create_missing_variable_plan()
    mock_registry.return_value = {"fake_tool": object()}

    result = route_analytics_question(
        llm=object(),
        question="Is customer satisfaction correlated with churn?",
        dataset_profile={
            "column_names": ["Age", "Churn", "Total Spend"],
        },
        tools=[object()],
    )

    report = result["execution_report"]

    assert result["routing_status"] == "needs_clarification"
    assert report["status"] == "needs_clarification"
    assert report["executed_tools"] == []
    assert report["total_steps"] == 0
    assert report["explanation"] == (
        "Customer Satisfaction is not available "
        "as a column in this dataset."
    )

    mock_execute.assert_not_called()


def test_missing_variable_explanation_skips_llm():
    execution_report = {
        "status": "needs_clarification",
        "objective": "Check customer satisfaction and churn",
        "explanation": (
            "Customer Satisfaction is not available "
            "as a column in this dataset."
        ),
        "results": [],
        "executed_tools": [],
        "total_steps": 0,
    }

    response = generate_analysis_explanation(
        llm=None,
        execution_report=execution_report,
    )

    assert response.status == "failed"
    assert "Customer Satisfaction" in response.summary
    assert response.findings == []
    assert response.tools_used == []
    assert any(
        "No analytics tools were executed" in item
        for item in response.limitations
    )
