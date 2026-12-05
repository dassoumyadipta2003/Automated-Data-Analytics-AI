
import json
from typing import Any

from langchain_core.messages import SystemMessage, HumanMessage

from src.agents.schemas import AnalyticsResponse
from src.agents.structured_output import (
    create_structured_response_generator,
    parse_analytics_response,
)


SYSTEM_PROMPT = """
You are the explanation component of an AI-powered data analytics agent.

Your task is to explain analytical results using ONLY the execution
report supplied by the Python analytics engine.

STRICT RULES:

1. Treat the execution report as the source of truth.
2. Never invent numerical results, correlations, p-values, sample sizes,
   statistical significance or analytical findings.
3. Never claim that a tool executed successfully if its status was
   not success.
4. Never turn a failed or rejected operation into a successful finding.
5. Explain statistical results accurately and clearly.
6. Distinguish correlation from causation.
7. Do not claim causation based only on observational correlation.
8. Mention relevant limitations and missing information.
9. If no analysis succeeded, return status "failed".
10. If only some planned operations succeeded, return status "partial".
11. If all planned operations succeeded, return status "success".
12. Include only tools that actually executed successfully in tools_used.
13. Do not generate additional calculations or make up missing results.
14. If a result is insufficient to support a conclusion, say so.

Your output must follow the supplied AnalyticsResponse schema.

You explain actual computation results. You do not execute Python tools.
"""


def prepare_execution_results(execution_report: dict) -> dict:
    """
    Separate successful results from failed, rejected and
    approval-required operations.
    """

    if not isinstance(execution_report, dict):
        raise TypeError("Execution report must be a dictionary.")

    results = execution_report.get("results", [])

    if not isinstance(results, list):
        raise ValueError("Execution report results must be a list.")

    successful = []
    unsuccessful = []

    for item in results:
        if not isinstance(item, dict):
            continue

        if item.get("status") == "success":
            successful.append({
                "tool_name": item.get("tool_name"),
                "result": item.get("result"),
            })
        else:
            unsuccessful.append({
                "tool_name": item.get("tool_name"),
                "status": item.get("status"),
                "error": item.get("error"),
            })

    return {
        "objective": execution_report.get("objective", ""),
        "execution_status": execution_report.get("status", "unknown"),
        "total_steps": execution_report.get("total_steps", len(results)),
        "successful_results": successful,
        "unsuccessful_operations": unsuccessful,
        "executed_tools": [
            item["tool_name"] for item in successful
        ],
    }


def validate_explanation(
    response: AnalyticsResponse,
    execution_context: dict,
) -> AnalyticsResponse:
    """
    Validate the response against actual execution information.

    Prevents the response from claiming that tools ran successfully
    when they did not.
    """

    if not isinstance(response, AnalyticsResponse):
        raise TypeError("Response must be an AnalyticsResponse.")

    actual_tools = set(execution_context["executed_tools"])
    reported_tools = set(response.tools_used)

    if not reported_tools.issubset(actual_tools):
        raise ValueError(
            "The response mentions tools that did not execute successfully."
        )

    if execution_context["execution_status"] == "failed":
        if response.status != "failed":
            raise ValueError(
                "A failed execution cannot produce a successful response."
            )

    if execution_context["execution_status"] == "partial":
        if response.status != "partial":
            raise ValueError(
                "A partially successful execution must produce a partial response."
            )

    if execution_context["execution_status"] == "success":
        if response.status != "success":
            raise ValueError(
                "A fully successful execution must produce a success response."
            )

    return response


def generate_analysis_explanation(
    llm: Any,
    execution_report: dict,
) -> AnalyticsResponse:
    """
    Generate a structured natural-language explanation
    grounded in the actual Python execution report.

    Unsupported requests are handled deterministically without
    invoking the explanation LLM.
    """

    if not isinstance(execution_report, dict):
        raise TypeError("Execution report must be a dictionary.")

    # Handle unavailable dataset variables directly.
    # No analytics tools succeeded or need to be executed.
    if execution_report.get("status") == "needs_clarification":
        explanation = execution_report.get(
            "explanation",
            "The requested analysis is not supported "
            "by the available dataset.",
        )

        return AnalyticsResponse(
            status="failed",
            summary=explanation,
            findings=[],
            limitations=[
                "The required variable is not available in the dataset.",
                "No analytics tools were executed.",
            ],
            tools_used=[],
        )

    # Prepare the actual Python execution results.
    execution_context = prepare_execution_results(execution_report)

    # Do not ask the LLM to invent an explanation when nothing succeeded.
    if not execution_context["successful_results"]:
        return AnalyticsResponse(
            status="failed",
            summary="The requested analysis could not be completed.",
            findings=[],
            limitations=[
                "No analytics operation completed successfully."
            ],
            tools_used=[],
        )

    if llm is None:
        raise ValueError("An LLM instance is required.")

    structured_llm = create_structured_response_generator(llm)

    user_message = f"""
ANALYTICAL OBJECTIVE:
{execution_context["objective"]}

EXECUTION STATUS:
{execution_context["execution_status"]}

SUCCESSFUL PYTHON COMPUTATION RESULTS:
{json.dumps(execution_context["successful_results"], indent=2, default=str)}

FAILED OR REJECTED OPERATIONS:
{json.dumps(execution_context["unsuccessful_operations"], indent=2, default=str)}

SUCCESSFULLY EXECUTED TOOLS:
{json.dumps(execution_context["executed_tools"])}

Prepare a clear explanation of the actual results.

Use only the supplied computation results.
Mention relevant limitations.
Do not invent missing information.
Use the correct overall execution status.
"""

    raw_response = structured_llm.invoke([
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=user_message),
    ])

    response = parse_analytics_response(raw_response)

    return validate_explanation(
        response,
        execution_context,
    )
