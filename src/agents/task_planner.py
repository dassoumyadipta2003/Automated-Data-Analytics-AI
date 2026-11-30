
import json
from typing import Any

from langchain_core.messages import SystemMessage, HumanMessage

from src.agents.schemas import AnalyticsPlan
from src.agents.structured_output import (
    create_structured_planner,
    parse_analytics_plan,
)
from src.agents.tool_safety import validate_tool_arguments


SYSTEM_PROMPT = """
You are the analytical task planner for an AI-powered data analytics agent.

Your job is to convert a user's natural-language question into a
structured analytical plan.

STRICT RULES:

1. Select tools only from the supplied available tools.
2. Use exact column names from the supplied dataset profile.
3. Never invent dataset columns, values, statistics or results.
4. Choose tools based on the user's actual analytical objective.
5. Use statistical tests only when the available dataset information
   supports the required variable types.
6. Use profiling or EDA when the question requires initial exploration.
7. Break complex questions into ordered analytical steps.
8. Keep the plan relevant. Do not add unnecessary operations.
9. Do not claim that any analysis has already been executed.
10. Do not generate Python code, SQL queries or shell commands.

The output must follow the supplied AnalyticsPlan schema.

Remember:
You are planning analysis, not performing calculations.
Actual calculations will be executed separately by approved Python tools.
"""


def _serialize_context(data: Any) -> str:
    """Convert context data into readable JSON."""
    return json.dumps(
        data,
        indent=2,
        ensure_ascii=False,
        default=str,
    )


def build_planner_context(
    dataset_profile: dict,
    tools: list,
    retrieved_context: str = "",
) -> dict:
    """
    Prepare dataset information and available tool descriptions
    for the analytical planner.
    """
    if not isinstance(dataset_profile, dict):
        raise TypeError("Dataset profile must be a dictionary.")

    if not tools:
        raise ValueError("At least one analytics tool is required.")

    tool_descriptions = []

    seen_names = set()

    for tool in tools:
        if not hasattr(tool, "name") or not hasattr(tool, "description"):
            raise TypeError("Every tool must have a name and description.")

        if tool.name in seen_names:
            raise ValueError(f"Duplicate tool name: {tool.name}")

        seen_names.add(tool.name)

        input_schema = tool.get_input_schema()

        tool_descriptions.append({
            "name": tool.name,
            "description": tool.description,
            "arguments_schema": input_schema.model_json_schema(),
        })

    return {
        "dataset_profile": dataset_profile,
        "available_tools": tool_descriptions,
        "retrieved_context": retrieved_context,
    }


def validate_analytics_plan(
    plan: AnalyticsPlan,
    tools: list,
) -> AnalyticsPlan:
    """
    Verify that every planned tool exists and its arguments
    match the registered tool's input schema.
    """
    registry = {tool.name: tool for tool in tools}

    if not registry:
        raise ValueError("No analytics tools are available.")

    for step_number, request in enumerate(plan.steps, start=1):

        if request.tool_name not in registry:
            raise ValueError(
                f"Step {step_number}: tool '{request.tool_name}' "
                "is not registered."
            )

        try:
            validate_tool_arguments(
                registry[request.tool_name],
                request.arguments,
            )
        except Exception as error:
            raise ValueError(
                f"Step {step_number}: invalid arguments for "
                f"'{request.tool_name}': {error}"
            ) from error

    return plan


def convert_question_to_plan(
    llm: Any,
    question: str,
    dataset_profile: dict,
    tools: list,
    retrieved_context: str = "",
) -> AnalyticsPlan:
    """
    Convert a natural-language analytics question into a
    validated multi-step AnalyticsPlan.

    The LLM only creates the plan. It does not execute tools
    or calculate statistical results.
    """
    if not isinstance(question, str) or not question.strip():
        raise ValueError("User question cannot be empty.")

    context = build_planner_context(
        dataset_profile=dataset_profile,
        tools=tools,
        retrieved_context=retrieved_context,
    )

    structured_llm = create_structured_planner(llm)

    user_message = f"""
USER QUESTION:
{question}

DATASET PROFILE:
{_serialize_context(context["dataset_profile"])}

AVAILABLE ANALYTICS TOOLS:
{_serialize_context(context["available_tools"])}

RETRIEVED REFERENCE CONTEXT:
{context["retrieved_context"] or "No additional reference context provided."}

Create an analytical plan for the user's question.

Use exact column names from the dataset profile.
Select only tools from the available tools list.
Provide the required arguments for every selected tool.
Do not report results because no tools have been executed yet.
"""

    response = structured_llm.invoke([
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=user_message),
    ])

    plan = parse_analytics_plan(response)

    return validate_analytics_plan(plan, tools)
