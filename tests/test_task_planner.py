
from langchain_core.tools import StructuredTool

from src.agents.schemas import (
    AnalyticsPlan,
    AnalyticsToolRequest,
)

from src.agents.task_planner import (
    build_planner_context,
    validate_analytics_plan,
    convert_question_to_plan,
)


# ---------------------------------------------------------
# MOCK ANALYTICS TOOL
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
    }


correlation_tool = StructuredTool.from_function(
    func=correlation_test,
    name="correlation_test",
    description="Measure correlation between two numeric columns.",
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


def create_valid_plan():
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
        explanation="Use Pearson correlation to measure their linear relationship.",
    )


# ---------------------------------------------------------
# CONTEXT TESTS
# ---------------------------------------------------------

def test_build_planner_context():
    context = build_planner_context(
        dataset_profile=create_profile(),
        tools=[correlation_tool],
    )

    assert "dataset_profile" in context
    assert "available_tools" in context
    assert context["available_tools"][0]["name"] == "correlation_test"


def test_retrieved_context_included():
    context = build_planner_context(
        dataset_profile=create_profile(),
        tools=[correlation_tool],
        retrieved_context="Pearson correlation measures linear association.",
    )

    assert "Pearson correlation" in context["retrieved_context"]


def test_empty_tools_rejected():
    try:
        build_planner_context(
            dataset_profile=create_profile(),
            tools=[],
        )
    except ValueError:
        return

    raise AssertionError("An empty tool list should be rejected.")


def test_duplicate_tools_rejected():
    try:
        build_planner_context(
            dataset_profile=create_profile(),
            tools=[correlation_tool, correlation_tool],
        )
    except ValueError:
        return

    raise AssertionError("Duplicate tools should be rejected.")


# ---------------------------------------------------------
# PLAN VALIDATION TESTS
# ---------------------------------------------------------

def test_valid_plan():
    plan = create_valid_plan()

    validated = validate_analytics_plan(
        plan,
        [correlation_tool],
    )

    assert validated is plan
    assert validated.steps[0].tool_name == "correlation_test"


def test_unregistered_tool_rejected():
    invalid_request = AnalyticsToolRequest.model_construct(
        tool_name="unknown_tool",
        arguments={},
        reasoning="Test invalid tool.",
    )

    plan = AnalyticsPlan.model_construct(
        objective="Test objective.",
        steps=[invalid_request],
        explanation="Test explanation.",
    )

    try:
        validate_analytics_plan(
            plan,
            [correlation_tool],
        )
    except ValueError:
        return

    raise AssertionError("Unregistered tools should be rejected.")


def test_invalid_tool_arguments_rejected():
    plan = AnalyticsPlan(
        objective="Measure correlation.",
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
        explanation="Test invalid arguments.",
    )

    try:
        validate_analytics_plan(
            plan,
            [correlation_tool],
        )
    except ValueError:
        return

    raise AssertionError("Invalid tool arguments should be rejected.")


# ---------------------------------------------------------
# NATURAL LANGUAGE CONVERSION TESTS
# ---------------------------------------------------------

def test_convert_question_to_plan():
    expected_plan = create_valid_plan()
    llm = FakeStructuredLLM(expected_plan)

    result = convert_question_to_plan(
        llm=llm,
        question="Does age have a relationship with total spending?",
        dataset_profile=create_profile(),
        tools=[correlation_tool],
    )

    assert isinstance(result, AnalyticsPlan)
    assert result.steps[0].tool_name == "correlation_test"
    assert result.steps[0].arguments["column_x"] == "Age"
    assert result.steps[0].arguments["column_y"] == "Total Spend"


def test_structured_planner_schema():
    llm = FakeStructuredLLM(create_valid_plan())

    convert_question_to_plan(
        llm=llm,
        question="Check the relationship between age and spending.",
        dataset_profile=create_profile(),
        tools=[correlation_tool],
    )

    assert llm.selected_schema is AnalyticsPlan


def test_question_and_dataset_context_sent_to_llm():
    llm = FakeStructuredLLM(create_valid_plan())

    convert_question_to_plan(
        llm=llm,
        question="Does age affect spending?",
        dataset_profile=create_profile(),
        tools=[correlation_tool],
    )

    messages = llm.received_messages

    combined_content = "\n".join(
        str(message.content) for message in messages
    )

    assert "Does age affect spending?" in combined_content
    assert "Total Spend" in combined_content
    assert "correlation_test" in combined_content


def test_empty_question_rejected():
    llm = FakeStructuredLLM(create_valid_plan())

    try:
        convert_question_to_plan(
            llm=llm,
            question="   ",
            dataset_profile=create_profile(),
            tools=[correlation_tool],
        )
    except ValueError:
        return

    raise AssertionError("An empty question should be rejected.")


def test_plan_with_invalid_arguments_rejected():
    invalid_plan = AnalyticsPlan(
        objective="Measure correlation.",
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
        explanation="Test invalid plan.",
    )

    llm = FakeStructuredLLM(invalid_plan)

    try:
        convert_question_to_plan(
            llm=llm,
            question="Check correlation.",
            dataset_profile=create_profile(),
            tools=[correlation_tool],
        )
    except ValueError:
        return

    raise AssertionError("Invalid plans should be rejected.")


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

    print("\n========== TASK PLANNER TEST SUMMARY ==========")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")
    print(f"Total:  {passed + failed}")

    if failed:
        raise SystemExit(1)
