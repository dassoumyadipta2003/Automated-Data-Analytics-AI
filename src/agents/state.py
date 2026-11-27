
"""Shared state schema for the AI analytics agent."""

import operator

from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class AnalyticsAgentState(TypedDict, total=False):
    """State shared between LangGraph workflow nodes."""

    # Conversation
    messages: Annotated[list[AnyMessage], add_messages]

    # User request
    user_question: str

    # Dataset information
    dataset_path: str
    dataset_profile: dict

    # Analysis planning
    analysis_type: str
    analysis_plan: str

    # Analysis execution
    analysis_results: dict
    analysis_status: str

    # Final response
    final_response: str

    # Error tracking
    errors: Annotated[list[str], operator.add]


def create_initial_state(
    user_question: str,
    dataset_path: str = ""
) -> AnalyticsAgentState:
    """Create the initial state for a new analytics request."""

    if not user_question.strip():
        raise ValueError("User question cannot be empty.")

    return {
        "messages": [],
        "user_question": user_question,
        "dataset_path": dataset_path,
        "dataset_profile": {},
        "analysis_type": "",
        "analysis_plan": "",
        "analysis_results": {},
        "analysis_status": "pending",
        "final_response": "",
        "errors": []
    }
