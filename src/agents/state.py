
"""Shared state schema for the AI analytics agent."""

import operator
from typing import Annotated, Optional, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class AnalyticsAgentState(TypedDict, total=False):
    """Serializable state shared between LangGraph workflow nodes."""

    # Conversation
    messages: Annotated[list[AnyMessage], add_messages]
    conversation_id: str
    conversation_context: str

    # User request
    user_question: str

    # Dataset information
    dataset_path: str
    dataset_id: str
    dataset_profile: dict

    # RAG
    retrieved_context: str
    retrieved_documents: list[dict]

    # Analysis planning
    analysis_type: str
    analysis_plan: str
    analytics_plan: Optional[dict]

    # Tool execution
    analysis_results: dict
    execution_report: dict
    approved_mutating_tools: list

    # Explanation
    explanation: Optional[dict]

    # Final response
    final_response: str
    analysis_status: str

    # Error tracking
    errors: Annotated[list[str], operator.add]


def create_initial_state(
    user_question: str,
    dataset_path: str = "",
    conversation_id: str = "default",
    approved_mutating_tools: Optional[list] = None,
) -> AnalyticsAgentState:
    """Create the initial state for an analytics request."""

    if not isinstance(user_question, str) or not user_question.strip():
        raise ValueError("User question cannot be empty.")

    if not isinstance(dataset_path, str):
        raise ValueError("dataset_path must be a string.")

    if not isinstance(conversation_id, str) or not conversation_id.strip():
        raise ValueError("conversation_id cannot be empty.")

    if approved_mutating_tools is not None:
        if not isinstance(approved_mutating_tools, list):
            raise ValueError("approved_mutating_tools must be a list.")

        if not all(
            isinstance(tool_name, str)
            for tool_name in approved_mutating_tools
        ):
            raise ValueError(
                "Every approved mutating tool name must be a string."
            )

    return {
        "messages": [],
        "conversation_id": conversation_id,
        "conversation_context": "",
        "user_question": user_question.strip(),
        "dataset_path": dataset_path,
        "dataset_id": "",
        "dataset_profile": {},
        "retrieved_context": "",
        "retrieved_documents": [],
        "analysis_type": "",
        "analysis_plan": "",
        "analytics_plan": None,
        "analysis_results": {},
        "execution_report": {},
        "approved_mutating_tools": approved_mutating_tools or [],
        "explanation": None,
        "final_response": "",
        "analysis_status": "pending",
        "errors": [],
    }
