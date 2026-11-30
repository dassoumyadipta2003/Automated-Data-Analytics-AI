
from pydantic import ValidationError
from langchain_core.tools import StructuredTool

from src.agents.schemas import (
    AnalyticsToolRequest,
    AnalyticsPlan,
    AnalysisFinding,
    AnalyticsResponse,
)

from src.agents.structured_output import (
    create_structured_tool_selector,
    create_structured_planner,
    create_structured_response_generator,
    validate_tool_request,
    parse_tool_request,
    parse_analytics_plan,
    parse_analytics_response,
)


# ---------------------------------------------------------
# MOCK LLM
# ---------------------------------------------------------

class FakeStructuredLLM:
    def __init__(self):
        self.selected_schema = None

    def with_structured_output(self, schema):
        self.selected_schema = schema
        return self


# ---------------------------------------------------------
# MOCK TOOL
# ---------------------------------------------------------

def calculate_average(column: str) -> dict:
    return {"column": column, "mean": 42.5}


average_tool = StructuredTool.from_function(
    func=calculate_average,
    name="calculate_average",
    description="Calculate an average.",
)


# ---------------------------------------------------------
# TOOL REQUEST TESTS
# ---------------------------------------------------------

def test_valid_tool_request():
    request = AnalyticsToolRequest(
        tool_name="correlation_test",
        arguments={
            "column_x": "Age",
            "column_y": "Spend",
            "method": "pearson",
        },
        reasoning="The user wants to measure the relationship between two numeric columns.",
    )

    assert request.tool_name == "correlation_test"
    assert request.arguments["column_x"] == "Age"


def test_invalid_tool_name():
    try:
        AnalyticsToolRequest(
            tool_name="execute_python",
            arguments={},
            reasoning="Invalid operation.",
        )
    except ValidationError:
        return

    raise AssertionError("An unapproved tool name should be rejected.")


def test_extra_fields_rejected():
    try:
        AnalyticsToolRequest(
            tool_name="profile_dataset",
            arguments={},
            reasoning="Profile the dataset.",
            arbitrary_field="not allowed",
        )
    except ValidationError:
        return

    raise AssertionError("Unexpected fields should be rejected.")


def test_empty_reasoning_rejected():
    try:
        AnalyticsToolRequest(
            tool_name="profile_dataset",
            arguments={},
            reasoning="",
        )
    except ValidationError:
        return

    raise AssertionError("Empty reasoning should be rejected.")


def test_parse_tool_request():
    data = {
        "tool_name": "profile_dataset",
        "arguments": {},
        "reasoning": "Understand the dataset structure.",
    }

    request = parse_tool_request(data)

    assert isinstance(request, AnalyticsToolRequest)
    assert request.tool_name == "profile_dataset"


# ---------------------------------------------------------
# ANALYTICS PLAN TESTS
# ---------------------------------------------------------

def test_valid_analytics_plan():
    plan = AnalyticsPlan(
        objective="Understand customer spending patterns.",
        steps=[
            AnalyticsToolRequest(
                tool_name="profile_dataset",
                arguments={},
                reasoning="Inspect the dataset first.",
            ),
            AnalyticsToolRequest(
                tool_name="generate_eda_report",
                arguments={},
                reasoning="Explore numerical and categorical patterns.",
            ),
        ],
        explanation="Start with profiling, followed by exploratory analysis.",
    )

    assert len(plan.steps) == 2
    assert plan.steps[0].tool_name == "profile_dataset"


def test_empty_plan_rejected():
    try:
        AnalyticsPlan(
            objective="Analyze the dataset.",
            steps=[],
            explanation="No steps.",
        )
    except ValidationError:
        return

    raise AssertionError("An empty analytics plan should be rejected.")


def test_parse_analytics_plan():
    data = {
        "objective": "Profile a dataset.",
        "steps": [
            {
                "tool_name": "profile_dataset",
                "arguments": {},
                "reasoning": "Inspect the dataset structure.",
            }
        ],
        "explanation": "Profiling is the first step.",
    }

    plan = parse_analytics_plan(data)

    assert isinstance(plan, AnalyticsPlan)
    assert len(plan.steps) == 1


# ---------------------------------------------------------
# FINAL RESPONSE TESTS
# ---------------------------------------------------------

def test_valid_analytics_response():
    response = AnalyticsResponse(
        status="success",
        summary="The analysis was completed.",
        findings=[
            AnalysisFinding(
                finding="Spending increases with the score.",
                evidence="Pearson correlation = 0.85.",
            )
        ],
        limitations=["Correlation does not establish causation."],
        tools_used=["correlation_test"],
    )

    assert response.status == "success"
    assert len(response.findings) == 1
    assert response.tools_used[0] == "correlation_test"


def test_invalid_response_status():
    try:
        AnalyticsResponse(
            status="unknown",
            summary="Analysis completed.",
        )
    except ValidationError:
        return

    raise AssertionError("Invalid response status should be rejected.")


def test_empty_summary_rejected():
    try:
        AnalyticsResponse(
            status="success",
            summary="",
        )
    except ValidationError:
        return

    raise AssertionError("An empty summary should be rejected.")


def test_parse_analytics_response():
    data = {
        "status": "success",
        "summary": "Dataset profiling completed.",
        "findings": [],
        "limitations": [],
        "tools_used": ["profile_dataset"],
    }

    response = parse_analytics_response(data)

    assert isinstance(response, AnalyticsResponse)
    assert response.status == "success"


# ---------------------------------------------------------
# TOOL REGISTRY VALIDATION
# ---------------------------------------------------------

def test_available_tool_validation():
    request = AnalyticsToolRequest(
        tool_name="profile_dataset",
        arguments={},
        reasoning="Inspect the dataset.",
    )

    profile_tool = StructuredTool.from_function(
        func=lambda: {"rows": 100},
        name="profile_dataset",
        description="Profile a dataset.",
    )

    result = validate_tool_request(
        request,
        [profile_tool],
    )

    assert result["tool"].name == "profile_dataset"
    assert result["arguments"] == {}


def test_unavailable_tool_validation():
    request = AnalyticsToolRequest(
        tool_name="profile_dataset",
        arguments={},
        reasoning="Inspect the dataset.",
    )

    try:
        validate_tool_request(
            request,
            [average_tool],
        )
    except ValueError:
        return

    raise AssertionError("Unavailable tools should be rejected.")


# ---------------------------------------------------------
# STRUCTURED OUTPUT LLM TESTS
# ---------------------------------------------------------

def test_structured_tool_selector():
    llm = FakeStructuredLLM()

    result = create_structured_tool_selector(llm)

    assert result is llm
    assert llm.selected_schema is AnalyticsToolRequest


def test_structured_planner():
    llm = FakeStructuredLLM()

    result = create_structured_planner(llm)

    assert result is llm
    assert llm.selected_schema is AnalyticsPlan


def test_structured_response_generator():
    llm = FakeStructuredLLM()

    result = create_structured_response_generator(llm)

    assert result is llm
    assert llm.selected_schema is AnalyticsResponse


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

    print("\n========== STRUCTURED OUTPUT TEST SUMMARY ==========")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")
    print(f"Total:  {passed + failed}")

    if failed:
        raise SystemExit(1)
