
from typing import Any

from pydantic import ValidationError

from src.agents.schemas import (
    AnalyticsToolRequest,
    AnalyticsPlan,
    AnalyticsResponse,
)


def create_structured_tool_selector(llm: Any):
    """
    Configure an LLM to return a validated analytics tool request.
    """
    if llm is None:
        raise ValueError("An LLM instance is required.")

    if not hasattr(llm, "with_structured_output"):
        raise TypeError(
            "The supplied LLM does not support with_structured_output()."
        )

    return llm.with_structured_output(AnalyticsToolRequest)


def create_structured_planner(llm: Any):
    """
    Configure an LLM to return a structured multi-step analytics plan.
    """
    if llm is None:
        raise ValueError("An LLM instance is required.")

    if not hasattr(llm, "with_structured_output"):
        raise TypeError(
            "The supplied LLM does not support with_structured_output()."
        )

    return llm.with_structured_output(AnalyticsPlan)


def create_structured_response_generator(llm: Any):
    """
    Configure an LLM to return a structured analytical response.
    """
    if llm is None:
        raise ValueError("An LLM instance is required.")

    if not hasattr(llm, "with_structured_output"):
        raise TypeError(
            "The supplied LLM does not support with_structured_output()."
        )

    return llm.with_structured_output(AnalyticsResponse)


def validate_tool_request(
    request: AnalyticsToolRequest,
    available_tools: list,
) -> dict:
    """
    Validate a structured tool request against the available tool registry.

    This checks that the requested tool is actually registered.
    The tool's own input schema validates its arguments when invoked.
    """
    if not isinstance(request, AnalyticsToolRequest):
        raise TypeError(
            "request must be an AnalyticsToolRequest instance."
        )

    registry = {
        tool.name: tool
        for tool in available_tools
    }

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
    """Parse and validate a dictionary as an analytics tool request."""
    if isinstance(data, AnalyticsToolRequest):
        return data

    return AnalyticsToolRequest.model_validate(data)


def parse_analytics_plan(data: Any) -> AnalyticsPlan:
    """Parse and validate a structured analytics plan."""
    if isinstance(data, AnalyticsPlan):
        return data

    return AnalyticsPlan.model_validate(data)


def parse_analytics_response(data: Any) -> AnalyticsResponse:
    """Parse and validate a structured analytical response."""
    if isinstance(data, AnalyticsResponse):
        return data

    return AnalyticsResponse.model_validate(data)
