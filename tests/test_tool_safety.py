
from langchain_core.tools import StructuredTool

from src.agents.schemas import AnalyticsToolRequest, AnalyticsPlan

from src.agents.tool_safety import (
    MUTATING_TOOL_NAMES,
    validate_tool_arguments,
    check_tool_permission,
    validate_registered_tool,
)

from src.agents.tool_executor import (
    build_tool_registry,
    execute_tool_request,
    execute_analytics_plan,
)


# ---------------------------------------------------------
# MOCK TOOLS
# ---------------------------------------------------------

def profile_dataset() -> dict:
    return {"rows": 100}


def calculate_average(column: str) -> dict:
    return {"column": column, "mean": 42.5}


def impute_missing_values() -> dict:
    return {"status": "cleaned"}


profile_tool = StructuredTool.from_function(
    func=profile_dataset,
    name="profile_dataset",
    description="Profile a dataset.",
)

average_tool = StructuredTool.from_function(
    func=calculate_average,
    name="calculate_average",
    description="Calculate an average.",
)

impute_tool = StructuredTool.from_function(
    func=impute_missing_values,
    name="impute_missing_values",
    description="Impute missing values.",
)


# ---------------------------------------------------------
# ARGUMENT VALIDATION
# ---------------------------------------------------------

def test_valid_arguments():
    result = validate_tool_arguments(
        average_tool,
        {"column": "Revenue"},
    )

    assert result == {"column": "Revenue"}


def test_missing_required_argument():
    try:
        validate_tool_arguments(average_tool, {})
    except Exception:
        return

    raise AssertionError("Missing required arguments should be rejected.")


def test_unknown_argument_rejected():
    try:
        validate_tool_arguments(
            average_tool,
            {
                "column": "Revenue",
                "unexpected": "value",
            },
        )
    except Exception:
        return

    raise AssertionError("Unknown arguments should be rejected.")


def test_non_dictionary_arguments_rejected():
    try:
        validate_tool_arguments(
            average_tool,
            ["Revenue"],
        )
    except TypeError:
        return

    raise AssertionError("Non-dictionary arguments should be rejected.")


def test_excessive_string_length_rejected():
    try:
        validate_tool_arguments(
            average_tool,
            {"column": "A" * 10001},
        )
    except ValueError:
        return

    raise AssertionError("Excessive string length should be rejected.")


def test_excessive_nesting_rejected():
    nested = {"column": {"a": {"b": {"c": {"d": {"e": "value"}}}}}}

    try:
        validate_tool_arguments(
            average_tool,
            nested,
        )
    except ValueError:
        return

    raise AssertionError("Excessive nesting should be rejected.")


# ---------------------------------------------------------
# PERMISSION TESTS
# ---------------------------------------------------------

def test_read_only_tool_does_not_require_approval():
    assert check_tool_permission("profile_dataset") is True


def test_mutating_tool_requires_approval():
    assert check_tool_permission("impute_missing_values") is False


def test_approved_mutating_tool_is_allowed():
    assert check_tool_permission(
        "impute_missing_values",
        {"impute_missing_values"},
    ) is True


def test_other_mutating_tools_still_require_approval():
    assert check_tool_permission(
        "handle_outliers",
        {"impute_missing_values"},
    ) is False


def test_mutating_tool_names_are_registered():
    assert "normalize_missing_values" in MUTATING_TOOL_NAMES
    assert "impute_missing_values" in MUTATING_TOOL_NAMES
    assert "handle_outliers" in MUTATING_TOOL_NAMES


# ---------------------------------------------------------
# REGISTRY TESTS
# ---------------------------------------------------------

def test_valid_registered_tool():
    validate_registered_tool(profile_tool)


def test_registry_builds():
    registry = build_tool_registry([
        profile_tool,
        average_tool,
    ])

    assert len(registry) == 2


# ---------------------------------------------------------
# EXECUTION SAFETY
# ---------------------------------------------------------

def test_read_only_tool_executes_without_approval():
    request = AnalyticsToolRequest(
        tool_name="profile_dataset",
        arguments={},
        reasoning="Inspect the dataset.",
    )

    result = execute_tool_request(
        request,
        build_tool_registry([profile_tool]),
    )

    assert result["status"] == "success"


def test_mutating_tool_blocked_without_approval():
    request = AnalyticsToolRequest(
        tool_name="impute_missing_values",
        arguments={},
        reasoning="Impute missing values.",
    )

    result = execute_tool_request(
        request,
        build_tool_registry([impute_tool]),
    )

    assert result["status"] == "approval_required"
    assert result["result"] is None


def test_mutating_tool_executes_with_approval():
    request = AnalyticsToolRequest(
        tool_name="impute_missing_values",
        arguments={},
        reasoning="Impute missing values.",
    )

    result = execute_tool_request(
        request,
        build_tool_registry([impute_tool]),
        approved_mutating_tools={"impute_missing_values"},
    )

    assert result["status"] == "success"



def test_invalid_arguments_never_execute():
    request = AnalyticsToolRequest(
        tool_name="profile_dataset",
        arguments={"unexpected": "value"},
        reasoning="Test invalid arguments.",
    )

    # Use an approved tool name with an intentionally incompatible schema.
    tool = StructuredTool.from_function(
        func=calculate_average,
        name="profile_dataset",
        description="Mock profile tool.",
    )

    result = execute_tool_request(
        request,
        build_tool_registry([tool]),
    )

    assert result["status"] == "failed"
    assert result["result"] is None
    assert "Unknown tool arguments" in result["error"]



# ---------------------------------------------------------
# PLAN EXECUTION SAFETY
# ---------------------------------------------------------

def test_plan_reports_approval_required():
    plan = AnalyticsPlan(
        objective="Clean the dataset.",
        steps=[
            AnalyticsToolRequest(
                tool_name="profile_dataset",
                arguments={},
                reasoning="Inspect the dataset.",
            ),
            AnalyticsToolRequest(
                tool_name="impute_missing_values",
                arguments={},
                reasoning="Impute missing values.",
            ),
        ],
        explanation="Profile before cleaning.",
    )

    report = execute_analytics_plan(
        plan,
        [profile_tool, impute_tool],
    )

    assert report["status"] == "partial"
    assert report["successful_steps"] == 1
    assert report["approval_required_steps"] == 1


def test_plan_executes_after_explicit_approval():
    plan = AnalyticsPlan(
        objective="Clean the dataset.",
        steps=[
            AnalyticsToolRequest(
                tool_name="impute_missing_values",
                arguments={},
                reasoning="Impute missing values.",
            )
        ],
        explanation="Clean the dataset.",
    )

    report = execute_analytics_plan(
        plan,
        [impute_tool],
        approved_mutating_tools={"impute_missing_values"},
    )

    assert report["status"] == "success"
    assert report["successful_steps"] == 1
    assert report["approval_required_steps"] == 0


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

    print("\n========== TOOL SAFETY TEST SUMMARY ==========")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")
    print(f"Total:  {passed + failed}")

    if failed:
        raise SystemExit(1)
