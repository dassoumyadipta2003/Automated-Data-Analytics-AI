
import json
from pathlib import Path
from datetime import datetime, timezone


PROJECT_ROOT = Path(__file__).resolve().parents[1]

QUESTIONS_FILE = PROJECT_ROOT / "evaluation" / "evaluation_questions.json"
TOOLS_FILE = PROJECT_ROOT / "evaluation" / "expected_tool_calls.json"
RESULTS_DIR = PROJECT_ROOT / "evaluation_results"


def load_json(path: Path) -> dict:
    """Load and validate a JSON evaluation file."""

    if not path.exists():
        raise FileNotFoundError(f"Evaluation file not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def validate_evaluation_datasets(
    questions_data: dict,
    tools_data: dict,
) -> None:
    """Check that both evaluation files contain matching question IDs."""

    questions = questions_data.get("questions", [])
    cases = tools_data.get("cases", [])

    question_ids = {item["id"] for item in questions}
    case_ids = {item["id"] for item in cases}

    if not questions:
        raise ValueError("No evaluation questions found.")

    if question_ids != case_ids:
        raise ValueError(
            "Question IDs do not match between evaluation files."
        )

    if len(question_ids) != len(questions):
        raise ValueError("Duplicate question IDs found.")

    if len(case_ids) != len(cases):
        raise ValueError("Duplicate case IDs found.")


def calculate_evaluation_summary(questions: list) -> dict:
    """Calculate the recorded evaluation outcome summary."""

    total = len(questions)

    results = {
        "pass": 0,
        "partial": 0,
        "fail": 0,
    }

    for question in questions:
        status = question.get("final_status", "fail")

        if status not in results:
            raise ValueError(
                f"Invalid evaluation status: {status}"
            )

        results[status] += 1

    return {
        "total_questions": total,
        "results": results,
        "pass_rate": round(
            results["pass"] / total * 100, 2
        ) if total else 0.0,
        "partial_rate": round(
            results["partial"] / total * 100, 2
        ) if total else 0.0,
        "fail_rate": round(
            results["fail"] / total * 100, 2
        ) if total else 0.0,
    }


def build_evaluation_report(
    questions_data: dict,
    tools_data: dict,
) -> dict:
    """Build a report from the recorded real-model evaluation."""

    questions = questions_data["questions"]
    cases = tools_data["cases"]

    case_lookup = {
        case["id"]: case
        for case in cases
    }

    detailed_results = []

    for question in questions:
        case = case_lookup[question["id"]]

        detailed_results.append({
            "id": question["id"],
            "question": question["question"],
            "category": question["category"],
            "initial_status": question["initial_status"],
            "final_status": question["final_status"],
            "expected_tools": case["expected_tools"],
            "execution_expected": case["execution_expected"],
            "observed_result": question.get(
                "observed_result", {}
            ),
            "notes": question.get("notes", ""),
        })

    return {
        "evaluation_name": (
            "Automated Data Analytics AI Agent Evaluation"
        ),
        "evaluation_type": questions_data.get(
            "evaluation_type", "unknown"
        ),
        "dataset": questions_data.get("dataset"),
        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "summary": calculate_evaluation_summary(questions),
        "tool_execution_expectations": {
            "total_cases": len(cases),
            "execution_expected": sum(
                case["execution_expected"]
                for case in cases
            ),
            "no_execution_expected": sum(
                not case["execution_expected"]
                for case in cases
            ),
        },
        "results": detailed_results,
        "limitations": [
            "This report summarizes previously recorded live Streamlit results.",
            "It does not execute the LLM or analytics tools.",
            "Expected tool names still require verification against the actual tool registry.",
            "Recorded PASS outcomes do not replace independent numerical correctness checks."
        ],
    }


def main() -> None:
    """Generate the recorded evaluation report."""

    print("\n========== ANALYTICS AGENT EVALUATION ==========\n")

    questions_data = load_json(QUESTIONS_FILE)
    tools_data = load_json(TOOLS_FILE)

    validate_evaluation_datasets(
        questions_data,
        tools_data,
    )

    report = build_evaluation_report(
        questions_data,
        tools_data,
    )

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_file = RESULTS_DIR / "evaluation_report.json"

    with output_file.open("w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False,
        )

    summary = report["summary"]

    print("DATASET VALIDATION: PASSED")
    print("TOTAL QUESTIONS:", summary["total_questions"])
    print("PASS:", summary["results"]["pass"])
    print("PARTIAL:", summary["results"]["partial"])
    print("FAIL:", summary["results"]["fail"])
    print("PASS RATE:", f'{summary["pass_rate"]}%')
    print("\nREPORT GENERATED:", output_file)


if __name__ == "__main__":
    main()
