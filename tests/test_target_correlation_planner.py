from langchain_core.tools import StructuredTool

from src.agents.schemas import AnalyticsPlan, AnalyticsToolRequest
from src.agents.task_planner import validate_analytics_plan


def target_correlation_tool(
    target_column: str,
    predictor_columns: list[str] | None = None,
    exclude_columns: list[str] | None = None,
    alpha: float = 0.05,
):
    return {"target_column": target_column}


target_tool = StructuredTool.from_function(
    func=target_correlation_tool,
    name="target_correlation",
    description="Rank numeric predictors by point-biserial correlation with a binary target.",
)


def profile():
    return {
        "numeric_columns": ["Age", "Tenure", "Support Calls", "CustomerID"],
        "binary_columns": ["Churn"],
        "categorical_columns": ["Subscription Type"],
        "identifier_columns": ["CustomerID"],
    }


def plan(arguments):
    return AnalyticsPlan(
        objective="Rank numeric predictors associated with churn.",
        steps=[
            AnalyticsToolRequest(
                tool_name="target_correlation",
                arguments=arguments,
                reasoning="The user asked for numerical predictors ranked against a binary target.",
            )
        ],
        explanation="Use point-biserial correlations for the binary target.",
    )


def test_target_correlation_plan_accepts_binary_target_and_predictors():
    result = validate_analytics_plan(
        plan({
            "target_column": "Churn",
            "predictor_columns": ["Age", "Tenure", "Support Calls"],
            "exclude_columns": ["CustomerID"],
        }),
        [target_tool],
        profile(),
    )
    assert result.steps[0].tool_name == "target_correlation"


def test_target_correlation_rejects_unknown_target_column():
    try:
        validate_analytics_plan(
            plan({"target_column": "Customer Churn"}),
            [target_tool],
            profile(),
        )
    except ValueError as exc:
        assert "Customer Churn" in str(exc)
    else:
        raise AssertionError("Unknown target columns must be rejected.")


def test_target_correlation_rejects_unknown_predictor_column():
    try:
        validate_analytics_plan(
            plan({
                "target_column": "Churn",
                "predictor_columns": ["Salary"],
            }),
            [target_tool],
            profile(),
        )
    except ValueError as exc:
        assert "Salary" in str(exc)
    else:
        raise AssertionError("Unknown predictor columns must be rejected.")


def test_target_correlation_rejects_target_as_predictor():
    try:
        validate_analytics_plan(
            plan({
                "target_column": "Churn",
                "predictor_columns": ["Age", "Churn"],
            }),
            [target_tool],
            profile(),
        )
    except ValueError as exc:
        assert "target_column" in str(exc)
    else:
        raise AssertionError("The target must not also be a predictor.")
