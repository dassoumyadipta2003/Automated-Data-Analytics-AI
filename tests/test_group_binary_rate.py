import pandas as pd
import pytest

from src.agents.tools import create_analytics_tools


def _tool(df):
    tools = create_analytics_tools(df)
    return next(tool for tool in tools if tool.name == "group_aggregate")


def test_binary_rate_returns_counts_and_percentages_for_numeric_target():
    df = pd.DataFrame({
        "Subscription Type": ["Basic", "Basic", "Basic", "Standard", "Standard"],
        "Churn": [1, 0, 1, 0, 0],
    })
    result = _tool(df).invoke({
        "group_by_column": "Subscription Type",
        "value_column": "Churn",
        "aggregation": "binary_rate",
    })

    assert result["positive_class"] == "1"
    assert result["target_classes"] == ["1", "0"]
    assert result["records"] == [
        {
            "Subscription Type": "Basic",
            "total_customers": 3,
            "customers_with_known_target": 3,
            "churned_customers": 2,
            "churn_rate_pct": pytest.approx(200 / 3),
        },
        {
            "Subscription Type": "Standard",
            "total_customers": 2,
            "customers_with_known_target": 2,
            "churned_customers": 0,
            "churn_rate_pct": 0.0,
        },
    ]


def test_binary_rate_supports_yes_no_target_and_missing_values():
    df = pd.DataFrame({
        "Contract Length": ["Monthly", "Monthly", "Monthly", "Annual"],
        "Churn": ["Yes", "No", None, "No"],
    })
    result = _tool(df).invoke({
        "group_by_column": "Contract Length",
        "value_column": "Churn",
        "aggregation": "binary_rate",
    })
    monthly = result["records"][0]
    assert result["positive_class"] == "Yes"
    assert monthly["Contract Length"] == "Monthly"
    assert monthly["total_customers"] == 3
    assert monthly["customers_with_known_target"] == 2
    assert monthly["churned_customers"] == 1
    assert monthly["churn_rate_pct"] == pytest.approx(50.0)


def test_binary_rate_rejects_non_binary_target():
    df = pd.DataFrame({
        "Category": ["A", "A", "B"],
        "Outcome": ["low", "medium", "high"],
    })
    with pytest.raises(ValueError, match="exactly two"):
        _tool(df).invoke({
            "group_by_column": "Category",
            "value_column": "Outcome",
            "aggregation": "binary_rate",
        })


def test_binary_rate_requires_explicit_positive_class_for_ambiguous_labels():
    df = pd.DataFrame({
        "Category": ["A", "A", "B", "B"],
        "Outcome": ["event", "nonevent", "event", "nonevent"],
    })
    with pytest.raises(ValueError, match="Cannot infer the positive class"):
        _tool(df).invoke({
            "group_by_column": "Category",
            "value_column": "Outcome",
            "aggregation": "binary_rate",
        })

    result = _tool(df).invoke({
        "group_by_column": "Category",
        "value_column": "Outcome",
        "aggregation": "binary_rate",
        "positive_value": "event",
    })
    assert result["positive_class"] == "event"
    assert all(record["churn_rate_pct"] == 50.0 for record in result["records"])
