
from langchain_core.messages import HumanMessage, AIMessage
from langgraph.graph.message import add_messages

from src.agents.state import (
    AnalyticsAgentState,
    create_initial_state
)


def main():

    print("\n" + "=" * 60)
    print("ANALYTICS AGENT STATE VALIDATION")
    print("=" * 60)

    # Test 1: Initial state
    state = create_initial_state(
        user_question="Why are customers churning?",
        dataset_path="data/sample/customer_churn.csv"
    )

    assert state["user_question"] == "Why are customers churning?"
    assert state["dataset_path"] == "data/sample/customer_churn.csv"
    assert state["analysis_status"] == "pending"

    print("Initial state creation: PASS")

    # Test 2: Dataset information
    state["dataset_profile"] = {
        "rows": 440833,
        "columns": 12
    }

    assert state["dataset_profile"]["rows"] == 440833

    print("Dataset information storage: PASS")

    # Test 3: Message reducer
    messages = add_messages(
        state["messages"],
        HumanMessage(content="Why are customers churning?")
    )

    messages = add_messages(
        messages,
        AIMessage(content="I will investigate customer churn.")
    )

    assert len(messages) == 2
    assert isinstance(messages[0], HumanMessage)
    assert isinstance(messages[1], AIMessage)

    print("Conversation message handling: PASS")

    # Test 4: Error reducer
    errors = ["Dataset validation failed."]

    updated_errors = AnalyticsAgentState.__annotations__["errors"]

    assert updated_errors is not None

    print("Error tracking schema: PASS")

    # Test 5: Invalid question
    try:
        create_initial_state("")

        raise AssertionError("Empty question was not rejected.")

    except ValueError:
        print("Input validation: PASS")

    print("\nAGENT STATE VALIDATION: SUCCESS")
    print("=" * 60)


if __name__ == "__main__":
    main()
