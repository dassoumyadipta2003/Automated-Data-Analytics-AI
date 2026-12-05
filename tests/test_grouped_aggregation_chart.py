
import json
import base64

import numpy as np
import pandas as pd
import plotly.io as pio

from src.agents.tools import create_analytics_tools
from src.visualisation.charts import grouped_numeric_bar_chart

def decode_plotly_array(values):
    if isinstance(values, dict) and "bdata" in values:
        raw = base64.b64decode(values["bdata"])
        return np.frombuffer(
            raw,
            dtype=np.dtype(values["dtype"])
        ).tolist()

    return np.asarray(values).tolist()


def test_grouped_numeric_bar_chart_sorts_sum_descending_and_labels_values():
    df = pd.DataFrame({
        "Category": ["A", "B", "A", "C", "B", "A"],
        "Amount": [10, 7, 5, 2, 3, 1],
    })

    figure = grouped_numeric_bar_chart(
        df,
        group_by_column="Category",
        value_column="Amount",
        aggregation="sum",
        ascending=False,
    )

    assert list(figure.data[0].x) == ["A", "B", "C"]
    assert np.asarray(figure.data[0].y).tolist() == [16, 10, 2]
    assert figure.data[0].texttemplate == "%{text:,.2f}"
    assert figure.data[0].textposition == "outside"


def test_grouped_numeric_bar_chart_supports_mean_and_ascending_order():
    df = pd.DataFrame({
        "Category": ["A", "A", "B", "B", "C"],
        "Amount": [2, 4, 10, 2, 3],
    })

    figure = grouped_numeric_bar_chart(
        df,
        group_by_column="Category",
        value_column="Amount",
        aggregation="mean",
        ascending=True,
    )

    assert list(figure.data[0].x) == ["A", "C", "B"]
    assert np.asarray(figure.data[0].y).tolist() == [3, 3, 6]


def test_grouped_numeric_bar_chart_excludes_null_and_placeholder_groups():
    df = pd.DataFrame({
        "Category": ["A", "UNKNOWN", None, "B"],
        "Amount": [5, 100, 200, 3],
    })

    figure = grouped_numeric_bar_chart(
        df,
        group_by_column="Category",
        value_column="Amount",
    )

    assert list(figure.data[0].x) == ["A", "B"]
    assert np.asarray(figure.data[0].y).tolist() == [5, 3]


def test_grouped_numeric_bar_chart_rejects_non_categorical_group_column():
    df = pd.DataFrame({"GroupID": [1, 2, 1], "Amount": [3, 4, 5]})

    try:
        grouped_numeric_bar_chart(
            df,
            group_by_column="GroupID",
            value_column="Amount",
        )
    except ValueError as exc:
        assert "categorical or binary" in str(exc)
    else:
        raise AssertionError("Expected non-categorical grouping column to fail")


def test_grouped_aggregation_chart_tool_returns_plotly_json():
    df = pd.DataFrame({
        "Category": ["A", "B", "A", "C"],
        "Amount": [10, 7, 5, 2],
    })
    tools = {tool.name: tool for tool in create_analytics_tools(df)}

    result = tools["grouped_aggregation_bar_chart"].invoke({
        "group_by_column": "Category",
        "value_column": "Amount",
        "aggregation": "sum",
        "top_n": 100,
        "ascending": False,
    })

    payload = json.loads(result)
    figure = pio.from_json(result)

    assert "data" in payload and "layout" in payload
    assert list(figure.data[0].x) == ["A", "B", "C"]
    assert decode_plotly_array(figure.data[0].y) == [15, 7, 2]
    assert figure.data[0].texttemplate == "%{text:,.2f}"


def test_grouped_aggregation_chart_tool_is_registered():
    df = pd.DataFrame({"Category": ["A", "B"], "Amount": [1, 2]})
    tools = {tool.name for tool in create_analytics_tools(df)}
    assert "grouped_aggregation_bar_chart" in tools
