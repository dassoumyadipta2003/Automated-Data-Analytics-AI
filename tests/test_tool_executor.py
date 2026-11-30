
import json

from langchain_core.tools import StructuredTool

from src.agents.schemas import (
    AnalyticsToolRequest,
    AnalyticsPlan,
)

from src.agents.tool_executor import (
    serialize_result,
    build_tool_registry,
    execute_tool_request,
    execute_analytics_plan,
    format_execution_context,
)


# ---------------------------------------------------------
# MOCK TOOLS
# ---------------------------------------------------------

def calculate_average(column: str) -> dict:
    return {
        "column": column,
        "mean": 42.5,
    }


def calculate_correlation(
    column_x: str,
    column_y: str,
) -> dict:
    return {
        "column_x": column_x,
        "column_y": column_y,
        "correlation": 0.85,
    }


def failing_analysis(column: str) -> dict:
    raise ValueError("Test analysis failure.")


average_tool = StructuredTool.from_function(
    func=calculate_average,
    name="profile_dataset",
    description="Calculate a mock average.",
)

correlation_tool = StructuredTool.from_function(
    func=calculate_correlation,
    name="correlation_test",
    description="Calculate a mock correlation.",
)

failing_tool = StructuredTool.from_function(
    func=failing_analysis,
    name="generate_eda_report",
    description="A tool that intentionally fails.",
)


def create_plan():
    return AnalyticsPlan(
        objective="Understand the relationship between customer variables.",
        steps=[
            AnalyticsToolRequest(
                tool_name="profile_dataset",
                arguments={"column": "Revenue"},
                reasoning="Inspect the dataset.",
            ),
            AnalyticsToolRequest(
                tool_name="correlation_test",
                arguments={
                    "column_x": "Age",
                    "column_y": "Revenue",
                },
                reasoning="Measure the relationship between variables.",
            ),
        ],
        explanation="Profile the dataset before calculating correlation.",
    )


# ---------------------------------------------------------
# REGISTRY TESTS
# ---------------------------------------------------------

def test_build_tool_registry():
    registry = build_tool_registry([
        average_tool,
        correlation_tool,
    ])

    assert len(registry) == 2
    assert "profile_dataset" in registry
    assert "correlation_test" in registry


def test_duplicate_tool_names_rejected():
    try:
        build_tool_registry([
            average_tool,
            average_tool,
        ])
    except ValueError:
        return

    raise AssertionError("Duplicate tool names should be rejected.")


def test_empty_registry():
    registry = build_tool_registry([])

    assert registry == {}


# ---------------------------------------------------------
# SINGLE TOOL EXECUTION TESTS
# ---------------------------------------------------------

def test_successful_tool_execution():
    request = AnalyticsToolRequest(
        tool_name="profile_dataset",
        arguments={"column": "Revenue"},
        reasoning="Calculate the average.",
    )

    registry = build_tool_registry([average_tool])

    result = execute_tool_request(request, registry)

    assert result["status"] == "success"
    assert result["result"]["mean"] == 42.5
    assert result["error"] is None


def test_unregistered_tool_rejected():
    request = AnalyticsToolRequest(
        tool_name="profile_dataset",
        arguments={"column": "Revenue"},
        reasoning="Calculate the average.",
    )

    result = execute_tool_request(request, {})

    assert result["status"] == "rejected"
    assert result["result"] is None


def test_tool_execution_failure():
    request = AnalyticsToolRequest(
        tool_name="generate_eda_report",
        arguments={"column": "Revenue"},
        reasoning="Run EDA.",
    )

    registry = build_tool_registry([failing_tool])

    result = execute_tool_request(request, registry)

    assert result["status"] == "failed"
    assert "Test analysis failure" in result["error"]


def test_invalid_tool_arguments():
    request = AnalyticsToolRequest(
        tool_name="profile_dataset",
        arguments={},
        reasoning="Calculate the average.",
    )

    registry = build_tool_registry([average_tool])

    result = execute_tool_request(request, registry)

    assert result["status"] == "failed"
    assert result["error"] is not None


# ---------------------------------------------------------
# MULTI-STEP EXECUTION TESTS
# ---------------------------------------------------------

def test_complete_analytics_plan():
    plan = create_plan()

    report = execute_analytics_plan(
        plan,
        [average_tool, correlation_tool],
    )

    assert report["status"] == "success"
    assert report["total_steps"] == 2
    assert report["successful_steps"] == 2
    assert report["failed_steps"] == 0
    assert report["rejected_steps"] == 0

    assert report["results"][0]["result"]["mean"] == 42.5
    assert report["results"][1]["result"]["correlation"] == 0.85


def test_partial_execution_failure():
    plan = AnalyticsPlan(
        objective="Run two analyses.",
        steps=[
            AnalyticsToolRequest(
                tool_name="profile_dataset",
                arguments={"column": "Revenue"},
                reasoning="Run the first analysis.",
            ),
            AnalyticsToolRequest(
                tool_name="generate_eda_report",
                arguments={"column": "Revenue"},
                reasoning="Run the second analysis.",
            ),
        ],
        explanation="Execute two independent analyses.",
    )

    report = execute_analytics_plan(
        plan,
        [average_tool, failing_tool],
    )

    assert report["status"] == "partial"
    assert report["successful_steps"] == 1
    assert report["failed_steps"] == 1


def test_all_tools_fail():
    plan = AnalyticsPlan(
        objective="Run a failing analysis.",
        steps=[
            AnalyticsToolRequest(
                tool_name="generate_eda_report",
                arguments={"column": "Revenue"},
                reasoning="Test error handling.",
            )
        ],
        explanation="This plan intentionally fails.",
    )

    report = execute_analytics_plan(
        plan,
        [failing_tool],
    )

    assert report["status"] == "failed"
    assert report["successful_steps"] == 0
    assert report["failed_steps"] == 1


def test_unregistered_tool_in_plan():
    plan = create_plan()

    report = execute_analytics_plan(
        plan,
        [average_tool],
    )

    assert report["status"] == "partial"
    assert report["successful_steps"] == 1
    assert report["rejected_steps"] == 1


def test_empty_tools_rejected():
    plan = create_plan()

    try:
        execute_analytics_plan(plan, [])
    except ValueError:
        return

    raise AssertionError("An empty tool list should be rejected.")


def test_dictionary_plan_is_accepted():
    plan = create_plan().model_dump()

    report = execute_analytics_plan(
        plan,
        [average_tool, correlation_tool],
    )

    assert report["status"] == "success"


# ---------------------------------------------------------
# RESULT HANDLING TESTS
# ---------------------------------------------------------

def test_serialize_result():
    result = serialize_result({
        "mean": 42.5,
        "values": [1, 2, 3],
    })

    assert result["mean"] == 42.5
    assert result["values"] == [1, 2, 3]


def test_format_execution_context():
    plan = create_plan()

    report = execute_analytics_plan(
        plan,
        [average_tool, correlation_tool],
    )

    context = format_execution_context(report)

    parsed = json.loads(context)

    assert parsed["status"] == "success"
    assert parsed["total_steps"] == 2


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

    print("\n========== TOOL EXECUTOR TEST SUMMARY ==========")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")
    print(f"Total:  {passed + failed}")

    if failed:
        raise SystemExit(1)
