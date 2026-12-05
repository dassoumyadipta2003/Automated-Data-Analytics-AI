import pandas as pd
import pytest

from src.agents.tools import create_analytics_tools
from src.agents.schemas import AnalyticsToolRequest


def _tool(df, name):
    tools = create_analytics_tools(df)
    return next(tool for tool in tools if tool.name == name)


def test_target_correlation_is_registered_and_ranks_predictors():
    df = pd.DataFrame({
        "CustomerID": [1, 2, 3, 4, 5, 6, 7, 8],
        "Support Calls": [0, 0, 1, 1, 3, 4, 5, 6],
        "Age": [20, 40, 30, 50, 25, 45, 35, 55],
        "Churn": [0, 0, 0, 0, 1, 1, 1, 1],
    })
    tool = _tool(df, "target_correlation")

    result = tool.invoke({
        "target_column": "Churn",
        "exclude_columns": ["CustomerID"],
    })

    assert result["method"] == "point-biserial"
    assert result["target_column"] == "Churn"
    assert result["predictor_count"] == 2
    assert result["results"][0]["predictor"] == "Support Calls"
    assert result["results"][0]["sample_size"] == 8


def test_target_correlation_supports_explicit_predictors():
    df = pd.DataFrame({
        "x": [1, 2, 3, 4, 5, 6],
        "y": [6, 5, 4, 3, 2, 1],
        "target": [0, 0, 0, 1, 1, 1],
    })
    result = _tool(df, "target_correlation").invoke({
        "target_column": "target",
        "predictor_columns": ["x"],
    })
    assert result["predictor_count"] == 1
    assert result["results"][0]["predictor"] == "x"


def test_target_correlation_tool_rejects_non_binary_target():
    df = pd.DataFrame({
        "x": [1, 2, 3, 4, 5, 6],
        "target": [0, 1, 2, 0, 1, 2],
    })
    tool = _tool(df, "target_correlation")
    with pytest.raises(Exception, match="exactly 2 observed classes"):
        tool.invoke({"target_column": "target"})


def test_target_correlation_is_an_allowed_planner_tool():
    request = AnalyticsToolRequest(
        tool_name="target_correlation",
        arguments={"target_column": "Churn"},
        reasoning="Rank numeric predictors against the binary churn target.",
    )
    assert request.tool_name == "target_correlation"
