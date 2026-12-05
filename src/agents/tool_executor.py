
import json
import logging
import time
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


logger = logging.getLogger("analytics_agent.execution")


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

    logger.info("Built analytics tool registry: %d tools", len(registry))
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

    tool_name = request.tool_name

    if tool_name not in registry:
        logger.warning("Tool rejected: %s is not registered", tool_name)
        return {
            "tool_name": tool_name,
            "status": "rejected",
            "reasoning": request.reasoning,
            "result": None,
            "error": f"Tool '{tool_name}' is not registered.",
        }

    if not check_tool_permission(
        tool_name,
        approved_mutating_tools,
    ):
        logger.warning("Tool approval required: %s", tool_name)
        return {
            "tool_name": tool_name,
            "status": "approval_required",
            "reasoning": request.reasoning,
            "result": None,
            "error": (
                f"Tool '{tool_name}' modifies the working dataset "
                "and requires explicit approval."
            ),
        }

    start_time = time.perf_counter()

    try:
        validated = validate_tool_request(
            request,
            list(registry.values()),
        )

        tool = validated["tool"]

        arguments = validate_tool_arguments(
            tool,
            validated["arguments"],
        )

        result = tool.invoke(arguments)

        duration_ms = round(
            (time.perf_counter() - start_time) * 1000, 2
        )

        logger.info(
            "Tool execution successful: %s | duration_ms=%.2f",
            tool_name,
            duration_ms,
        )

        return {
            "tool_name": tool_name,
            "status": "success",
            "reasoning": request.reasoning,
            "result": serialize_result(result),
            "error": None,
            "duration_ms": duration_ms,
        }

    except Exception as error:
        duration_ms = round(
            (time.perf_counter() - start_time) * 1000, 2
        )

        logger.exception(
            "Tool execution failed: %s | duration_ms=%.2f",
            tool_name,
            duration_ms,
        )

        return {
            "tool_name": tool_name,
            "status": "failed",
            "reasoning": request.reasoning,
            "result": None,
            "error": str(error),
            "duration_ms": duration_ms,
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

    plan_start_time = time.perf_counter()

    registry = build_tool_registry(tools)

    execution_results = []

    for step_number, request in enumerate(plan.steps, start=1):
        logger.info(
            "Executing analytics plan step %d/%d: %s",
            step_number,
            len(plan.steps),
            request.tool_name,
        )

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

    total_duration_ms = round(
        (time.perf_counter() - plan_start_time) * 1000, 2
    )

    logger.info(
        "Analytics plan completed | status=%s | successful=%d | "
        "failed=%d | rejected=%d | approval_required=%d | "
        "duration_ms=%.2f",
        overall_status,
        len(successful),
        len(failed),
        len(rejected),
        len(approval_required),
        total_duration_ms,
    )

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
        "total_duration_ms": total_duration_ms,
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
