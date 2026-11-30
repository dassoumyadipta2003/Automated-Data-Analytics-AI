
import json
from typing import Any

from src.agents.schemas import (
    AnalyticsPlan,
    AnalyticsToolRequest,
)

from src.agents.structured_output import (
    parse_analytics_plan,
    validate_tool_request,
)

from src.agents.tool_safety import (
    validate_tool_arguments,
    check_tool_permission,
    validate_registered_tool,
)


def serialize_result(result: Any) -> Any:
    """Convert tool output into JSON-compatible data."""
    try:
        return json.loads(
            json.dumps(result, default=str, ensure_ascii=False)
        )
    except (TypeError, ValueError):
        return str(result)


def build_tool_registry(tools: list) -> dict:
    """Build a registry of approved tools and reject duplicate names."""
    registry = {}

    for tool in tools:
        validate_registered_tool(tool)

        if tool.name in registry:
            raise ValueError(f"Duplicate tool name: {tool.name}")

        registry[tool.name] = tool

    return registry


def execute_tool_request(
    request: AnalyticsToolRequest,
    registry: dict,
    approved_mutating_tools: set[str] | None = None,
) -> dict:
    """Validate permissions and arguments before executing one tool."""

    if not isinstance(request, AnalyticsToolRequest):
        raise TypeError(
            "request must be an AnalyticsToolRequest instance."
        )

    if request.tool_name not in registry:
        return {
            "tool_name": request.tool_name,
            "status": "rejected",
            "reasoning": request.reasoning,
            "result": None,
            "error": f"Tool '{request.tool_name}' is not registered.",
        }

    # Check permission before execution.
    if not check_tool_permission(
        request.tool_name,
        approved_mutating_tools,
    ):
        return {
            "tool_name": request.tool_name,
            "status": "approval_required",
            "reasoning": request.reasoning,
            "result": None,
            "error": (
                f"Tool '{request.tool_name}' modifies the working dataset "
                "and requires explicit approval."
            ),
        }

    try:
        validated = validate_tool_request(
            request,
            list(registry.values()),
        )

        tool = validated["tool"]

        # Validate arguments against the tool's Pydantic schema.
        arguments = validate_tool_arguments(
            tool,
            validated["arguments"],
        )

        result = tool.invoke(arguments)

        return {
            "tool_name": request.tool_name,
            "status": "success",
            "reasoning": request.reasoning,
            "result": serialize_result(result),
            "error": None,
        }

    except Exception as error:
        return {
            "tool_name": request.tool_name,
            "status": "failed",
            "reasoning": request.reasoning,
            "result": None,
            "error": str(error),
        }


def execute_analytics_plan(
    plan: AnalyticsPlan,
    tools: list,
    approved_mutating_tools: set[str] | None = None,
) -> dict:
    """
    Execute a structured analytics plan sequentially.

    Mutating operations require explicit approval.
    A failed or rejected operation does not stop later steps.
    """

    if not isinstance(plan, AnalyticsPlan):
        plan = parse_analytics_plan(plan)

    if not tools:
        raise ValueError("At least one analytics tool is required.")

    registry = build_tool_registry(tools)

    execution_results = []

    for step_number, request in enumerate(plan.steps, start=1):
        result = execute_tool_request(
            request,
            registry,
            approved_mutating_tools=approved_mutating_tools,
        )

        result["step"] = step_number
        execution_results.append(result)

    successful = [
        item for item in execution_results
        if item["status"] == "success"
    ]

    failed = [
        item for item in execution_results
        if item["status"] == "failed"
    ]

    rejected = [
        item for item in execution_results
        if item["status"] == "rejected"
    ]

    approval_required = [
        item for item in execution_results
        if item["status"] == "approval_required"
    ]

    if len(successful) == len(execution_results):
        overall_status = "success"
    elif successful:
        overall_status = "partial"
    else:
        overall_status = "failed"

    return {
        "status": overall_status,
        "objective": plan.objective,
        "plan_explanation": plan.explanation,
        "total_steps": len(execution_results),
        "successful_steps": len(successful),
        "failed_steps": len(failed),
        "rejected_steps": len(rejected),
        "approval_required_steps": len(approval_required),
        "executed_tools": [
            item["tool_name"] for item in successful
        ],
        "results": execution_results,
    }


def format_execution_context(execution_report: dict) -> str:
    """Format actual execution results for downstream LLM context."""

    if not isinstance(execution_report, dict):
        raise TypeError("Execution report must be a dictionary.")

    return json.dumps(
        execution_report,
        indent=2,
        ensure_ascii=False,
        default=str,
    )
