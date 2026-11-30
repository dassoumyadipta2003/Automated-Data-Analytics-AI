
import json
from typing import Any, Optional

from src.agents.tool_router import route_analytics_question
from src.agents.result_explainer import generate_analysis_explanation


DEFAULT_HISTORY_LIMIT = 5
MAX_CONTEXT_CHARS = 12000


def _serialize(value: Any) -> str:
    """Convert values into JSON-safe text."""
    try:
        return json.dumps(value, indent=2, default=str)
    except (TypeError, ValueError):
        return str(value)


def _compact(value: Any, max_chars: int = 4000) -> str:
    """Keep conversation context within a reasonable size."""
    serialized = _serialize(value)

    if len(serialized) > max_chars:
        return serialized[:max_chars] + "\n... [truncated]"

    return serialized


def create_conversation_state(
    conversation_id: str,
    dataset_id: str = "",
) -> dict:
    """Create an empty state for a conversation."""
    if not isinstance(conversation_id, str) or not conversation_id.strip():
        raise ValueError("conversation_id cannot be empty.")

    return {
        "conversation_id": conversation_id,
        "dataset_id": dataset_id,
        "turns": [],
    }


def build_conversation_context(
    conversation_state: dict,
    max_history_turns: int = DEFAULT_HISTORY_LIMIT,
) -> str:
    """
    Build context from previous user questions, plans and actual results.

    Only completed conversation turns are included.
    """
    if not isinstance(conversation_state, dict):
        raise ValueError("conversation_state must be a dictionary.")

    turns = conversation_state.get("turns", [])

    if not isinstance(turns, list):
        raise ValueError("Conversation turns must be a list.")

    if not isinstance(max_history_turns, int) or max_history_turns < 0:
        raise ValueError("max_history_turns must be a non-negative integer.")

    if not turns or max_history_turns == 0:
        return ""

    selected_turns = turns[-max_history_turns:]
    context_parts = [
        "CONVERSATION HISTORY",
        "Use this history to understand references such as "
        "'it', 'those results', 'the previous analysis', and follow-up questions.",
        "Previous results are historical context, not new calculations.",
        "For a new calculation, select and execute the appropriate analytics tools.",
    ]

    for index, turn in enumerate(selected_turns, start=1):
        context_parts.append(
            f"\nTURN {index}\n"
            f"User question: {turn.get('question', '')}\n"
            f"Previous analytical plan:\n"
            f"{_compact(turn.get('plan', {}), 2000)}\n"
            f"Previous execution results:\n"
            f"{_compact(turn.get('execution_report', {}), 4000)}\n"
            f"Previous explanation:\n"
            f"{_compact(turn.get('explanation', {}), 2000)}"
        )

    context = "\n".join(context_parts)

    if len(context) > MAX_CONTEXT_CHARS:
        context = context[-MAX_CONTEXT_CHARS:]

    return context


def run_conversational_analytics(
    llm,
    question: str,
    dataset_profile: dict,
    tools: list,
    conversation_state: Optional[dict] = None,
    retrieved_context: str = "",
    approved_mutating_tools: Optional[set] = None,
    max_history_turns: int = DEFAULT_HISTORY_LIMIT,
) -> dict:
    """
    Run one conversational analytics turn.

    Flow:
    1. Load previous conversation context.
    2. Route the current question into an analytical plan.
    3. Execute approved analytics tools.
    4. Explain the actual execution results.
    5. Save this turn for future follow-up questions.
    """
    if llm is None:
        raise ValueError("llm cannot be None.")

    if not isinstance(question, str) or not question.strip():
        raise ValueError("question cannot be empty.")

    if not isinstance(dataset_profile, dict):
        raise ValueError("dataset_profile must be a dictionary.")

    if not isinstance(tools, list) or not tools:
        raise ValueError("tools must be a non-empty list.")

    if conversation_state is None:
        conversation_state = create_conversation_state(
            conversation_id="default"
        )

    if not isinstance(conversation_state, dict):
        raise ValueError("conversation_state must be a dictionary.")

    if not isinstance(conversation_state.get("turns", []), list):
        raise ValueError("Conversation turns must be a list.")

    # Work on a copy so a failed turn does not modify the caller's state.
    updated_state = {
        **conversation_state,
        "turns": list(conversation_state.get("turns", [])),
    }

    conversation_context = build_conversation_context(
        updated_state,
        max_history_turns=max_history_turns,
    )

    combined_context = "\n\n".join(
        part for part in [
            retrieved_context.strip() if isinstance(retrieved_context, str) else "",
            conversation_context,
        ]
        if part
    )

    # Route the current question using the previous conversation as context.
    routing_result = route_analytics_question(
        llm=llm,
        question=question.strip(),
        dataset_profile=dataset_profile,
        tools=tools,
        retrieved_context=combined_context,
        approved_mutating_tools=approved_mutating_tools,
    )

    execution_report = routing_result.get("execution_report")

    if not isinstance(execution_report, dict):
        raise ValueError(
            "The routing result did not contain a valid execution report."
        )

    # Explain only the actual execution report.
    explanation = generate_analysis_explanation(
        llm=llm,
        execution_report=execution_report,
    )

    explanation_data = (
        explanation.model_dump()
        if hasattr(explanation, "model_dump")
        else explanation
    )

    if not isinstance(explanation_data, dict):
        raise ValueError("The explanation must be a dictionary or Pydantic model.")

    # Store this turn for future follow-up questions.
    turn = {
        "question": question.strip(),
        "plan": routing_result.get("plan", {}),
        "execution_report": execution_report,
        "explanation": explanation_data,
    }

    updated_state["turns"].append(turn)

    return {
        "conversation_state": updated_state,
        "routing_result": routing_result,
        "execution_report": execution_report,
        "explanation": explanation_data,
        "conversation_context": combined_context,
    }
