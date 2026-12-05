"""Grounded natural-language explanations for analytics execution results."""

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

Explain analytical results using ONLY the execution report supplied by the
Python analytics engine.

STRICT RULES:
1. Treat the execution report as the source of truth.
2. Never invent numerical results, correlations, p-values, sample sizes,
   statistical significance or analytical findings.
3. Never claim that a tool executed successfully if its status was not success.
4. Never turn a failed, rejected or approval-required operation into a finding.
5. Explain statistical results accurately and clearly.
6. Distinguish correlation from causation.
7. Do not claim causation based only on observational correlation.
8. Mention relevant limitations and missing information.
9. Include only tools that actually executed successfully in tools_used.
10. Do not generate additional calculations or make up missing results.
11. If a result is insufficient to support a conclusion, say so.
12. Set status based on the actual execution outcome: success, partial or failed.
13. For independent two-group tests, report each group's sample size only from
    its explicit group-specific sample-size field (group_a_sample_size or
    group_b_sample_size). Never label the combined sample_size as either
    group's sample size.
14. If group-specific sample-size fields are absent, state that separate group
    sample sizes were not supplied; do not infer or calculate them.

Your output must follow the supplied AnalyticsResponse schema.
You explain actual computation results. You do not execute Python tools.
"""


VALID_STATUSES = {"success", "partial", "failed"}


def _authoritative_status(execution_report: dict, successful: list, unsuccessful: list) -> str:
    """Return status based on actual tool outcomes, not the LLM's wording."""
    reported_status = execution_report.get("status")
    if reported_status in VALID_STATUSES:
        return reported_status

    if not successful:
        return "failed"
    if unsuccessful:
        return "partial"
    return "success"


def prepare_execution_results(execution_report: dict) -> dict:
    """Separate successful results from failed/rejected operations."""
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
        "execution_status": _authoritative_status(
            execution_report, successful, unsuccessful
        ),
        "total_steps": execution_report.get("total_steps", len(results)),
        "successful_results": successful,
        "unsuccessful_operations": unsuccessful,
        "executed_tools": [
            item["tool_name"] for item in successful if item.get("tool_name")
        ],
    }


def validate_explanation(
    response: AnalyticsResponse,
    execution_context: dict,
) -> AnalyticsResponse:
    """Enforce tool provenance and align status to actual execution.

    The LLM may choose an inconsistent status label. That mismatch should not
    discard valid Python results or crash the whole workflow: the Python
    execution report is authoritative, so the returned status is corrected.
    Claims about tools that did not succeed remain a hard validation error.
    """
    if not isinstance(response, AnalyticsResponse):
        raise TypeError("Response must be an AnalyticsResponse.")

    actual_tools = set(execution_context["executed_tools"])
    reported_tools = set(response.tools_used)

    if not reported_tools.issubset(actual_tools):
        raise ValueError(
            "The response mentions tools that did not execute successfully."
        )

    expected_status = execution_context.get("execution_status")
    if expected_status not in VALID_STATUSES:
        raise ValueError("Execution context contains an invalid status.")

    if response.status != expected_status:
        response = response.model_copy(update={"status": expected_status})

    return response


def generate_analysis_explanation(
    llm: Any,
    execution_report: dict,
) -> AnalyticsResponse:
    """Generate a structured explanation grounded in Python tool results."""
    if not isinstance(execution_report, dict):
        raise TypeError("Execution report must be a dictionary.")

    if execution_report.get("status") == "needs_clarification":
        explanation = execution_report.get(
            "explanation",
            "The requested analysis is not supported by the available dataset.",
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

    execution_context = prepare_execution_results(execution_report)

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

AUTHORITATIVE EXECUTION STATUS:
{execution_context["execution_status"]}

SUCCESSFUL PYTHON COMPUTATION RESULTS:
{json.dumps(execution_context["successful_results"], indent=2, default=str)}

FAILED OR REJECTED OPERATIONS:
{json.dumps(execution_context["unsuccessful_operations"], indent=2, default=str)}

SUCCESSFULLY EXECUTED TOOLS:
{json.dumps(execution_context["executed_tools"])}

Prepare a clear explanation of the actual results. Use only supplied results,
mention relevant limitations, and do not invent missing information.
The status must match the authoritative execution status above.
"""

    raw_response = structured_llm.invoke([
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=user_message),
    ])
    response = parse_analytics_response(raw_response)

    return validate_explanation(response, execution_context)
