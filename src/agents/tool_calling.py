
import json
from typing import Any

from langchain_core.messages import HumanMessage, ToolMessage


def bind_analytics_tools(llm: Any, tools: list):
    """
    Bind the approved analytics tools to a LangChain chat model.

    The model can request tool execution, but Python remains
    responsible for executing the actual analytics functions.
    """
    if llm is None:
        raise ValueError("An LLM instance is required.")

    if not tools:
        raise ValueError("At least one analytics tool is required.")

    tool_names = [tool.name for tool in tools]

    if len(tool_names) != len(set(tool_names)):
        raise ValueError("Tool names must be unique.")

    if not hasattr(llm, "bind_tools"):
        raise TypeError("The supplied LLM does not support bind_tools().")

    return llm.bind_tools(tools)


def _serialize_tool_result(result: Any) -> str:
    """Convert tool output into a string suitable for a ToolMessage."""
    try:
        return json.dumps(result, default=str, ensure_ascii=False)
    except (TypeError, ValueError):
        return str(result)


def _extract_response_content(content: Any) -> str:
    """Normalize an LLM response into readable text."""
    if isinstance(content, str):
        return content

    if isinstance(content, list):
        parts = []

        for item in content:
            if isinstance(item, dict):
                text = item.get("text")

                if text:
                    parts.append(str(text))
            elif item:
                parts.append(str(item))

        return "\n".join(parts)

    return str(content) if content is not None else ""


def run_tool_calling(
    llm,
    tools: list,
    question: str,
    max_iterations: int = 5,
) -> dict:
    """
    Run an LLM tool-calling cycle.

    Flow:
        1. Send the question to the LLM.
        2. Receive requested tool calls.
        3. Validate each tool against the approved tool registry.
        4. Execute approved tools in Python.
        5. Send tool results back to the LLM.
        6. Return the final LLM response.

    No arbitrary LLM-generated Python code is executed.
    """

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question cannot be empty.")

    if not isinstance(max_iterations, int) or max_iterations < 1:
        raise ValueError("max_iterations must be a positive integer.")

    tool_registry = {}

    for tool in tools:
        if not hasattr(tool, "name") or not hasattr(tool, "invoke"):
            raise TypeError("Every tool must have a name and invoke() method.")

        if tool.name in tool_registry:
            raise ValueError(f"Duplicate tool name: {tool.name}")

        tool_registry[tool.name] = tool

    bound_llm = bind_analytics_tools(llm, tools)

    messages = [HumanMessage(content=question)]
    executed_tools = []

    for iteration in range(1, max_iterations + 1):

        response = bound_llm.invoke(messages)

        tool_calls = getattr(response, "tool_calls", None) or []

        # No tool calls means the model has produced its final answer.
        if not tool_calls:
            return {
                "status": "success",
                "question": question,
                "final_response": _extract_response_content(
                    response.content
                ),
                "executed_tools": executed_tools,
                "iterations": iteration,
            }

        # Preserve the assistant message containing tool requests.
        messages.append(response)

        for tool_call in tool_calls:
            tool_name = tool_call.get("name")
            tool_args = tool_call.get("args", {})
            tool_call_id = tool_call.get("id")

            if not tool_call_id:
                raise ValueError("LLM returned a tool call without an ID.")

            if not isinstance(tool_args, dict):
                tool_args = {}

            if tool_name not in tool_registry:
                result = {
                    "status": "error",
                    "error": f"Tool '{tool_name}' is not approved.",
                }

                executed_tools.append({
                    "tool": tool_name,
                    "status": "rejected",
                })

            else:
                try:
                    result = tool_registry[tool_name].invoke(tool_args)

                    executed_tools.append({
                        "tool": tool_name,
                        "status": "success",
                    })

                except Exception as error:
                    result = {
                        "status": "error",
                        "error": str(error),
                    }

                    executed_tools.append({
                        "tool": tool_name,
                        "status": "failed",
                        "error": str(error),
                    })

            messages.append(
                ToolMessage(
                    content=_serialize_tool_result(result),
                    tool_call_id=tool_call_id,
                    name=tool_name or "unknown_tool",
                )
            )

    return {
        "status": "max_iterations_reached",
        "question": question,
        "final_response": "",
        "executed_tools": executed_tools,
        "iterations": max_iterations,
        "message": (
            "The maximum number of tool-calling iterations was reached "
            "before the model returned a final answer."
        ),
    }
