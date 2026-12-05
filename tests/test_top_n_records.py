
import pandas as pd

from src.agents.tools import create_analytics_tools


def test_top_n_records():
    df = pd.DataFrame({
        "CustomerID": [101, 102, 103, 104, 105],
        "Total Spend": [500, 900, 300, 1200, 750],
    })

    tools = create_analytics_tools(df)

    ranking_tool = next(
        tool for tool in tools
        if tool.name == "top_n_records"
    )

    result = ranking_tool.invoke({
        "identifier_column": "CustomerID",
        "value_column": "Total Spend",
        "top_n": 3,
    })

    assert result["status"] == "success"
    assert result["returned_records"] == 3

    assert result["records"] == [
        {"CustomerID": 104, "Total Spend": 1200},
        {"CustomerID": 102, "Total Spend": 900},
        {"CustomerID": 105, "Total Spend": 750},
    ]

    print("\nTOP-N TEST PASSED")
    print(result)


if __name__ == "__main__":
    test_top_n_records()
