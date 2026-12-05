
"""Structured-output configuration and validation for the analytics agent."""

from typing import Any

from langchain_openai import ChatOpenAI

from src.agents.schemas import (
    AnalyticsToolRequest,
    AnalyticsPlan,
    AnalyticsResponse,
)


def _create_structured_output(llm: Any, schema: type):
    if llm is None:
        raise ValueError("An LLM instance is required.")

    if not hasattr(llm, "with_structured_output"):
        raise TypeError(
            "The supplied LLM does not support with_structured_output()."
        )

    # Real OpenAI client: use function calling to support flexible
    # dictionary arguments without the strict JSON-schema restriction.
    if isinstance(llm, ChatOpenAI):
        return llm.with_structured_output(
            schema,
            method="function_calling",
            strict=False,
        )

    # Test doubles and compatible wrappers retain the original interface.
    return llm.with_structured_output(schema)


def create_structured_tool_selector(llm: Any):
    return _create_structured_output(llm, AnalyticsToolRequest)


def create_structured_planner(llm: Any):
    return _create_structured_output(llm, AnalyticsPlan)


def create_structured_response_generator(llm: Any):
    return _create_structured_output(llm, AnalyticsResponse)


def validate_tool_request(
    request: AnalyticsToolRequest,
    available_tools: list,
) -> dict:
    if not isinstance(request, AnalyticsToolRequest):
        raise TypeError(
            "request must be an AnalyticsToolRequest instance."
        )

    registry = {tool.name: tool for tool in available_tools}

    if request.tool_name not in registry:
        raise ValueError(
            f"Tool '{request.tool_name}' is not available."
        )

    return {
        "tool": registry[request.tool_name],
        "arguments": request.arguments,
        "reasoning": request.reasoning,
    }


def parse_tool_request(data: Any) -> AnalyticsToolRequest:
    if isinstance(data, AnalyticsToolRequest):
        return data
    return AnalyticsToolRequest.model_validate(data)


def parse_analytics_plan(data: Any) -> AnalyticsPlan:
    if isinstance(data, AnalyticsPlan):
        return data
    return AnalyticsPlan.model_validate(data)


def parse_analytics_response(data: Any) -> AnalyticsResponse:
    if isinstance(data, AnalyticsResponse):
        return data
    return AnalyticsResponse.model_validate(data)
