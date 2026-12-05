import pandas as pd
import pytest

from src.analytics.cleaning import missingness_summary
from src.agents.tools import create_analytics_tools


def test_missing_values_in_same_row_are_counted_once_for_row_drop():
    df = pd.DataFrame({
        "A": [None, 2, 3],
        "B": [None, 5, 6],
        "C": [None, 8, 9],
    })

    result = missingness_summary(df)

    assert result["total_rows"] == 3
    assert result["actual_missing_cells"] == 3
    assert result["rows_with_actual_missing"] == 1
    assert result["complete_rows"] == 2
    assert result["rows_after_dropping_actual_missing"] == 2
    assert result["rows_removed_if_dropping_actual_missing"] == 1
    assert result["actual_missing_cells_per_affected_row"] == {"3": 1}


def test_missing_values_spread_across_different_rows():
    df = pd.DataFrame({
        "A": [None, 2, 3],
        "B": [4, None, 6],
        "C": [7, 8, None],
    })

    result = missingness_summary(df)

    assert result["actual_missing_cells"] == 3
    assert result["rows_with_actual_missing"] == 3
    assert result["complete_rows"] == 0
    assert result["rows_after_dropping_actual_missing"] == 0
    assert result["actual_missing_cells_per_affected_row"] == {"1": 3}


def test_placeholder_tokens_are_reported_separately_from_actual_nulls():
    df = pd.DataFrame({"A": [None, "UNKNOWN", "ok"], "B": [1, 2, 3]})

    result = missingness_summary(df)

    assert result["actual_missing_cells"] == 1
    assert result["placeholder_cells"] == 1
    assert result["rows_with_actual_missing"] == 1
    assert result["rows_with_actual_missing_or_placeholders"] == 2
    assert result["complete_rows"] == 2
    assert result["complete_rows_after_treating_placeholders_as_missing"] == 1


def test_missingness_summary_does_not_modify_dataframe():
    df = pd.DataFrame({"A": [None, 2], "B": ["UNKNOWN", "x"]})
    before = df.copy(deep=True)

    missingness_summary(df)

    pd.testing.assert_frame_equal(df, before)


def test_registered_tool_returns_row_level_summary():
    df = pd.DataFrame({"A": [None, 2, 3], "B": [None, 5, 6]})
    tools = {tool.name: tool for tool in create_analytics_tools(df)}

    assert "missingness_summary" in tools
    result = tools["missingness_summary"].invoke({})

    assert result["actual_missing_cells"] == 2
    assert result["rows_with_actual_missing"] == 1
    assert result["complete_rows"] == 2
