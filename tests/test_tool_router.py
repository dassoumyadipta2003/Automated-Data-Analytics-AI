
from langchain_core.tools import StructuredTool

from src.agents.schemas import (
    AnalyticsPlan,
    AnalyticsToolRequest,
)

from src.agents.tool_router import (
    route_analytics_question,
    get_routing_summary,
)


# ---------------------------------------------------------
# MOCK ANALYTICS TOOLS
# ---------------------------------------------------------

def correlation_test(
    column_x: str,
    column_y: str,
    method: str = "pearson",
    alpha: float = 0.05,
) -> dict:
    return {
        "column_x": column_x,
        "column_y": column_y,
        "method": method,
        "correlation": 0.85,
        "p_value": 0.001,
    }


def profile_dataset() -> dict:
    return {
        "rows": 1000,
        "columns": 3,
    }


correlation_tool = StructuredTool.from_function(
    func=correlation_test,
    name="correlation_test",
    description="Measure correlation between two numeric columns.",
)

profile_tool = StructuredTool.from_function(
    func=profile_dataset,
    name="profile_dataset",
    description="Profile the dataset.",
)


# ---------------------------------------------------------
# MOCK STRUCTURED LLM
# ---------------------------------------------------------

class FakeStructuredLLM:
    def __init__(self, response):
        self.response = response
        self.selected_schema = None
        self.received_messages = None

    def with_structured_output(self, schema):
        self.selected_schema = schema
        return self

    def invoke(self, messages):
        self.received_messages = messages
        return self.response


# ---------------------------------------------------------
# SAMPLE DATA
# ---------------------------------------------------------

def create_profile():
    return {
        "rows": 1000,
        "columns": 3,
        "column_names": [
            "CustomerID",
            "Age",
            "Total Spend",
        ],
        "numeric_columns": [
            "Age",
            "Total Spend",
        ],
        "categorical_columns": [],
    }


def create_correlation_plan():
    return AnalyticsPlan(
        objective="Measure the relationship between age and spending.",
        steps=[
            AnalyticsToolRequest(
                tool_name="correlation_test",
                arguments={
                    "column_x": "Age",
                    "column_y": "Total Spend",
                    "method": "pearson",
                },
                reasoning="Both variables are numeric.",
            )
        ],
        explanation="Use Pearson correlation to measure their relationship.",
    )


# ---------------------------------------------------------
# ROUTING TESTS
# ---------------------------------------------------------

def test_question_routes_to_correlation_tool():
    llm = FakeStructuredLLM(create_correlation_plan())

    result = route_analytics_question(
        llm=llm,
        question="Does age correlate with total spending?",
        dataset_profile=create_profile(),
        tools=[correlation_tool],
    )

    assert result["routing_status"] == "completed"
    assert result["execution_report"]["status"] == "success"
    assert result["execution_report"]["executed_tools"] == [
        "correlation_test"
    ]


def test_correct_arguments_reach_tool():
    llm = FakeStructuredLLM(create_correlation_plan())

    result = route_analytics_question(
        llm=llm,
        question="Check the relationship between age and spending.",
        dataset_profile=create_profile(),
        tools=[correlation_tool],
    )

    tool_result = result["execution_report"]["results"][0]["result"]

    assert tool_result["column_x"] == "Age"
    assert tool_result["column_y"] == "Total Spend"
    assert tool_result["method"] == "pearson"
    assert tool_result["correlation"] == 0.85


def test_multiple_tools_are_routed_sequentially():
    plan = AnalyticsPlan(
        objective="Profile the dataset and measure correlation.",
        steps=[
            AnalyticsToolRequest(
                tool_name="profile_dataset",
                arguments={},
                reasoning="Inspect the dataset first.",
            ),
            AnalyticsToolRequest(
                tool_name="correlation_test",
                arguments={
                    "column_x": "Age",
                    "column_y": "Total Spend",
                },
                reasoning="Measure the relationship.",
            ),
        ],
        explanation="Profile first, then calculate correlation.",
    )

    llm = FakeStructuredLLM(plan)

    result = route_analytics_question(
        llm=llm,
        question="Profile the data and check age against spending.",
        dataset_profile=create_profile(),
        tools=[profile_tool, correlation_tool],
    )

    report = result["execution_report"]

    assert report["status"] == "success"
    assert report["total_steps"] == 2
    assert report["successful_steps"] == 2
    assert report["executed_tools"] == [
        "profile_dataset",
        "correlation_test",
    ]


def test_unregistered_tool_is_rejected():
    invalid_request = AnalyticsToolRequest.model_construct(
        tool_name="unknown_tool",
        arguments={},
        reasoning="Test unregistered tool.",
    )

    invalid_plan = AnalyticsPlan.model_construct(
        objective="Test invalid routing.",
        steps=[invalid_request],
        explanation="Test unregistered tool handling.",
    )

    llm = FakeStructuredLLM(invalid_plan)

    try:
        route_analytics_question(
            llm=llm,
            question="Run an analysis.",
            dataset_profile=create_profile(),
            tools=[correlation_tool],
        )
    except ValueError:
        return

    raise AssertionError("An unregistered tool should not be routed.")


def test_invalid_tool_arguments_are_rejected():
    invalid_plan = AnalyticsPlan(
        objective="Calculate correlation.",
        steps=[
            AnalyticsToolRequest(
                tool_name="correlation_test",
                arguments={
                    "column_x": "Age",
                    "unexpected": "value",
                },
                reasoning="Test invalid arguments.",
            )
        ],
        explanation="Test argument validation.",
    )

    llm = FakeStructuredLLM(invalid_plan)

    try:
        route_analytics_question(
            llm=llm,
            question="Calculate correlation.",
            dataset_profile=create_profile(),
            tools=[correlation_tool],
        )
    except ValueError:
        return

    raise AssertionError("Invalid arguments should be rejected.")


def test_empty_question_rejected():
    llm = FakeStructuredLLM(create_correlation_plan())

    try:
        route_analytics_question(
            llm=llm,
            question="",
            dataset_profile=create_profile(),
            tools=[correlation_tool],
        )
    except ValueError:
        return

    raise AssertionError("An empty question should be rejected.")


def test_empty_tool_list_rejected():
    llm = FakeStructuredLLM(create_correlation_plan())

    try:
        route_analytics_question(
            llm=llm,
            question="Calculate correlation.",
            dataset_profile=create_profile(),
            tools=[],
        )
    except ValueError:
        return

    raise AssertionError("An empty tool list should be rejected.")


# ---------------------------------------------------------
# ROUTING SUMMARY TESTS
# ---------------------------------------------------------

def test_routing_summary():
    llm = FakeStructuredLLM(create_correlation_plan())

    result = route_analytics_question(
        llm=llm,
        question="Does age correlate with spending?",
        dataset_profile=create_profile(),
        tools=[correlation_tool],
    )

    summary = get_routing_summary(result)

    assert summary["planned_tools"] == ["correlation_test"]
    assert summary["executed_tools"] == ["correlation_test"]
    assert summary["execution_status"] == "success"
    assert summary["successful_steps"] == 1


def test_invalid_routing_summary_input():
    try:
        get_routing_summary("invalid")
    except TypeError:
        return

    raise AssertionError("Invalid routing input should be rejected.")


# ---------------------------------------------------------
# RUN ALL TESTS
# ---------------------------------------------------------

if __name__ == "__main__":
    test_functions = [
        value
        for name, value in globals().copy().items()
        if name.startswith("test_") and callable(value)
    ]

    passed = 0
    failed = 0

    for test in test_functions:
        try:
            test()
            print(f"PASS: {test.__name__}")
            passed += 1
        except Exception as error:
            print(f"FAIL: {test.__name__}: {error}")
            failed += 1

    print("\n========== TOOL ROUTER TEST SUMMARY ==========")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")
    print(f"Total:  {passed + failed}")

    if failed:
        raise SystemExit(1)
