
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.agents.tools import create_analytics_tools


DATASET = ROOT / "data" / "sample" / "customer_churn.csv"
EXPECTED_FILE = ROOT / "evaluation" / "expected_tool_calls.json"


def main():
    print("\n========== TOOL REGISTRY EVALUATION ==========")

    with EXPECTED_FILE.open("r", encoding="utf-8") as file:
        evaluation = json.load(file)

    if not DATASET.exists():
        raise FileNotFoundError(f"Dataset not found: {DATASET}")

    df = pd.read_csv(DATASET)

    actual_tools = {
        tool.name for tool in create_analytics_tools(df)
    }

    print(f"\nREGISTERED TOOLS: {len(actual_tools)}")

    errors = []

    for case in evaluation["cases"]:
        case_id = case["id"]
        expected_tools = set(case["expected_tools"])
        execution_expected = case["execution_expected"]

        missing_tools = expected_tools - actual_tools

        if missing_tools:
            errors.append(
                f"Q{case_id}: Missing registered tools: "
                f"{sorted(missing_tools)}"
            )

        if not execution_expected and expected_tools:
            errors.append(
                f"Q{case_id}: No-execution case has expected tools."
            )

    if errors:
        print("\nREGISTRY VALIDATION: FAILED")
        for error in errors:
            print("-", error)
        raise SystemExit(1)

    print("REGISTRY VALIDATION: PASSED")
    print(f"EVALUATION CASES CHECKED: {len(evaluation['cases'])}")
    print("All expected tools are registered.")
    print("No-execution cases have empty expected tool lists.")


if __name__ == "__main__":
    main()
