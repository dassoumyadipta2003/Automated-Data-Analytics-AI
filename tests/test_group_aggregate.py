import pandas as pd
import pytest

from src.agents.tools import create_analytics_tools


def test_group_aggregate_product_revenue():
    df = pd.DataFrame({
        "ItemPurchased": ["Shoes", "Hat", "Shoes", "Bag"],
        "Amount": [100, 30, 50, 80],
    })
    tools = {tool.name: tool for tool in create_analytics_tools(df)}
    result = tools["group_aggregate"].invoke({
        "group_by_column": "ItemPurchased",
        "value_column": "Amount",
        "aggregation": "sum",
        "top_n": 2,
        "ascending": False,
    })
    assert result["records"] == [
        {"ItemPurchased": "Shoes", "sum_Amount": 150.0},
        {"ItemPurchased": "Bag", "sum_Amount": 80.0},
    ]


def test_group_aggregate_rejects_missing_column():
    df = pd.DataFrame({"Category": ["A"], "Sales": [10]})
    tools = {tool.name: tool for tool in create_analytics_tools(df)}
    with pytest.raises(Exception):
        tools["group_aggregate"].invoke({
            "group_by_column": "Region",
            "value_column": "Sales",
        })
