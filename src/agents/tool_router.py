
from typing import Any

from src.agents.task_planner import convert_question_to_plan
from src.agents.tool_executor import (
    execute_analytics_plan,
    build_tool_registry,
)


def route_analytics_question(
    llm: Any,
    question: str,
    dataset_profile: dict,
    tools: list,
    retrieved_context: str = "",
    approved_mutating_tools: set[str] | None = None,
) -> dict:
    """
    Convert a natural-language question into a validated plan,
    then route each planned operation to its registered analytics tool.

    Flow:
        User question
            -> Task planner
            -> Validated AnalyticsPlan
            -> Tool registry
            -> Tool execution
            -> Execution report

    The LLM selects tools, while Python executes the actual operations.
    """

    if not isinstance(question, str) or not question.strip():
        raise ValueError("User question cannot be empty.")

    if not isinstance(dataset_profile, dict):
        raise TypeError("Dataset profile must be a dictionary.")

    if not tools:
        raise ValueError("At least one analytics tool is required.")

    # Confirm that the supplied tools form a valid registry.
    registry = build_tool_registry(tools)

    # Step 1: Convert the question into a validated analytical plan.
    plan = convert_question_to_plan(
        llm=llm,
        question=question,
        dataset_profile=dataset_profile,
        tools=list(registry.values()),
        retrieved_context=retrieved_context,
    )

    # Step 2: Execute the plan using approved Python tools.
    execution_report = execute_analytics_plan(
        plan=plan,
        tools=list(registry.values()),
        approved_mutating_tools=approved_mutating_tools,
    )

    return {
        "question": question,
        "plan": plan.model_dump(),
        "routing_status": "completed",
        "execution_report": execution_report,
    }


def get_routing_summary(routing_result: dict) -> dict:
    """
    Produce a compact summary of which tools were selected
    and what happened during execution.
    """

    if not isinstance(routing_result, dict):
        raise TypeError("Routing result must be a dictionary.")

    plan = routing_result.get("plan", {})
    report = routing_result.get("execution_report", {})

    planned_tools = [
        step.get("tool_name")
        for step in plan.get("steps", [])
    ]

    return {
        "question": routing_result.get("question", ""),
        "planned_tools": planned_tools,
        "executed_tools": report.get("executed_tools", []),
        "execution_status": report.get("status", "unknown"),
        "total_steps": report.get("total_steps", 0),
        "successful_steps": report.get("successful_steps", 0),
        "failed_steps": report.get("failed_steps", 0),
        "rejected_steps": report.get("rejected_steps", 0),
        "approval_required_steps": report.get(
            "approval_required_steps", 0
        ),
    }
