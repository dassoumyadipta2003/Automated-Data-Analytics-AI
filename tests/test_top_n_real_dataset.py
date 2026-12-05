
import pandas as pd

from src.agents.tools import create_analytics_tools


df = pd.read_csv("data/sample/customer_churn.csv")

tools = create_analytics_tools(df)

ranking_tool = next(
    tool for tool in tools
    if tool.name == "top_n_records"
)

result = ranking_tool.invoke({
    "identifier_column": "CustomerID",
    "value_column": "Total Spend",
    "top_n": 10,
})

print("\n========== TOP 10 CUSTOMERS ==========")

for index, record in enumerate(result["records"], start=1):
    print(
        f"{index}. Customer ID: {record['CustomerID']} "
        f"| Total Spend: {record['Total Spend']}"
    )

print("\nReturned records:", result["returned_records"])
print("Original dataset shape:", df.shape)
