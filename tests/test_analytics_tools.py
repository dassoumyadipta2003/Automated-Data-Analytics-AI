
import json

import numpy as np
import pandas as pd

from src.agents.tools import create_analytics_tools


def create_test_dataset():
    """Create a dataset suitable for testing analytics tools."""
    n = 60

    score = np.arange(1, n + 1)

    return pd.DataFrame({
        "CustomerID": np.arange(1001, 1001 + n),
        "Score": score.astype(float),
        "Spend": (score * 2 + (score % 5)).astype(float),
        "Group": ["A", "B"] * 30,
        "Segment": ["X"] * 20 + ["Y"] * 20 + ["Z"] * 20,
        "Category": ["Red", "Blue"] * 30,
        "Date": pd.date_range("2025-01-01", periods=n, freq="D"),
    })


def get_tools():
    df = create_test_dataset()
    tools = create_analytics_tools(df)
    return df, {tool.name: tool for tool in tools}


def test_tool_creation():
    _, tools = get_tools()

    assert len(tools) == 23

    expected_tools = {
        "profile_dataset",
        "generate_eda_report",
        "select_statistical_tests",
        "correlation_test",
        "welch_t_test",
        "mann_whitney_test",
        "chi_square_test",
        "one_way_anova",
        "kruskal_wallis_test",
        "detect_missing_values",
        "normalize_missing_values",
        "impute_missing_values",
        "handle_outliers",
        "generate_cleaning_report",
        "numerical_distribution_chart",
        "categorical_distribution_chart",
        "correlation_heatmap",
        "time_series_plot",
        "top_n_records",
        "group_aggregate",
         "target_correlation",
         "missingness_summary",
         "grouped_aggregation_bar_chart",
    }

    assert set(tools.keys()) == expected_tools


def test_profile_tool():
    _, tools = get_tools()

    result = tools["profile_dataset"].invoke({})

    assert isinstance(result, dict)
    assert result


def test_eda_tool():
    _, tools = get_tools()

    result = tools["generate_eda_report"].invoke({})

    assert isinstance(result, dict)
    assert result


def test_statistical_test_selector_tool():
    _, tools = get_tools()

    result = tools["select_statistical_tests"].invoke({})

    assert isinstance(result, dict)
    assert "recommended_tests" in result
    assert "skipped_tests" in result


def test_correlation_tool():
    _, tools = get_tools()

    result = tools["correlation_test"].invoke({
        "column_x": "Score",
        "column_y": "Spend",
        "method": "pearson",
        "alpha": 0.05,
    })

    assert isinstance(result, dict)
    assert result


def test_welch_t_test_tool():
    _, tools = get_tools()

    result = tools["welch_t_test"].invoke({
        "value_column": "Score",
        "group_column": "Group",
        "group_a": "A",
        "group_b": "B",
    })

    assert isinstance(result, dict)
    assert result


def test_mann_whitney_tool():
    _, tools = get_tools()

    result = tools["mann_whitney_test"].invoke({
        "value_column": "Score",
        "group_column": "Group",
        "group_a": "A",
        "group_b": "B",
    })

    assert isinstance(result, dict)
    assert result


def test_chi_square_tool():
    _, tools = get_tools()

    result = tools["chi_square_test"].invoke({
        "column_a": "Group",
        "column_b": "Category",
    })

    assert isinstance(result, dict)
    assert result


def test_anova_tool():
    _, tools = get_tools()

    result = tools["one_way_anova"].invoke({
        "value_column": "Score",
        "group_column": "Segment",
    })

    assert isinstance(result, dict)
    assert result


def test_kruskal_wallis_tool():
    _, tools = get_tools()

    result = tools["kruskal_wallis_test"].invoke({
        "value_column": "Score",
        "group_column": "Segment",
    })

    assert isinstance(result, dict)
    assert result


def test_missing_values_tool():
    _, tools = get_tools()

    result = tools["detect_missing_values"].invoke({})

    assert isinstance(result, dict)


def test_normalize_missing_values_tool():
    _, tools = get_tools()

    result = tools["normalize_missing_values"].invoke({})

    assert result["status"] == "success"


def test_impute_missing_values_tool():
    _, tools = get_tools()

    result = tools["impute_missing_values"].invoke({})

    assert result["status"] == "success"
    assert "remaining_missing_values" in result


def test_outlier_tool():
    _, tools = get_tools()

    result = tools["handle_outliers"].invoke({
        "method": "cap"
    })

    assert result["status"] == "success"
    assert "report" in result


def test_cleaning_report_tool():
    _, tools = get_tools()

    result = tools["generate_cleaning_report"].invoke({})

    assert isinstance(result, dict)


def test_numerical_chart_tool():
    _, tools = get_tools()

    result = tools["numerical_distribution_chart"].invoke({
        "column": "Score",
        "plot_type": "histogram",
    })

    assert isinstance(result, str)
    chart = json.loads(result)
    assert "data" in chart
    assert "layout" in chart


def test_categorical_chart_tool():
    _, tools = get_tools()

    result = tools["categorical_distribution_chart"].invoke({
        "column": "Category",
        "top_n": 5,
    })

    assert isinstance(result, str)
    chart = json.loads(result)
    assert "data" in chart


def test_correlation_heatmap_tool():
    _, tools = get_tools()

    result = tools["correlation_heatmap"].invoke({})

    assert isinstance(result, str)
    chart = json.loads(result)
    assert "data" in chart


def test_time_series_tool():
    _, tools = get_tools()

    result = tools["time_series_plot"].invoke({
        "date_column": "Date",
        "value_column": "Score",
        "frequency": "D",
    })

    assert isinstance(result, str)
    chart = json.loads(result)
    assert "data" in chart


def test_original_dataframe_is_not_modified():
    df = create_test_dataset()
    original = df.copy(deep=True)

    tools = create_analytics_tools(df)
    tool_map = {tool.name: tool for tool in tools}

    tool_map["normalize_missing_values"].invoke({})
    tool_map["impute_missing_values"].invoke({})
    tool_map["handle_outliers"].invoke({"method": "cap"})

    pd.testing.assert_frame_equal(df, original)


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

    print("\n========== ANALYTICS TOOL TEST SUMMARY ==========")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")
    print(f"Total:  {passed + failed}")

    if failed:
        raise SystemExit(1)


def test_group_aggregate_sums_revenue_by_product():
    df = pd.DataFrame({
        "ItemPurchased": ["Shoes", "Hat", "Shoes", "Bag", "Hat", "Shoes"],
        "Amount": [100, 30, 50, 80, 20, 25],
    })
    tools = {tool.name: tool for tool in create_analytics_tools(df)}

    result = tools["group_aggregate"].invoke({
        "group_by_column": "ItemPurchased",
        "value_column": "Amount",
        "aggregation": "sum",
        "top_n": 10,
        "ascending": False,
    })

    assert result["status"] == "success"
    assert result["records"] == [
        {"ItemPurchased": "Shoes", "sum_Amount": 175.0},
        {"ItemPurchased": "Bag", "sum_Amount": 80.0},
        {"ItemPurchased": "Hat", "sum_Amount": 50.0},
    ]


def test_group_aggregate_returns_bottom_groups_when_ascending():
    df = pd.DataFrame({"Category": ["A", "B", "A", "C"], "Sales": [5, 2, 3, 1]})
    tools = {tool.name: tool for tool in create_analytics_tools(df)}

    result = tools["group_aggregate"].invoke({
        "group_by_column": "Category",
        "value_column": "Sales",
        "aggregation": "sum",
        "top_n": 2,
        "ascending": True,
    })

    assert result["records"] == [
        {"Category": "C", "sum_Sales": 1.0},
        {"Category": "B", "sum_Sales": 2.0},
    ]


def test_group_aggregate_rejects_non_numeric_measure():
    df = pd.DataFrame({"Category": ["A", "B"], "Amount": ["bad", "unknown"]})
    tools = {tool.name: tool for tool in create_analytics_tools(df)}

    try:
        tools["group_aggregate"].invoke({
            "group_by_column": "Category",
            "value_column": "Amount",
            "aggregation": "sum",
        })
    except Exception as error:
        assert "No valid grouped observations" in str(error)
    else:
        raise AssertionError("Expected invalid numeric measure to be rejected")
