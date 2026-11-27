
"""Tests for LangGraph conversation memory."""

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from src.agents.state import create_initial_state
from src.agents.workflow import create_analytics_graph


def main():

    print("\n" + "=" * 60)
    print("LANGGRAPH CONVERSATION MEMORY VALIDATION")
    print("=" * 60)

    captured_prompts = []

    # Mock LLM and record the messages it receives.
    def mock_llm(prompt_value):

        messages = prompt_value.to_messages()

        captured_prompts.append(messages)

        return AIMessage(
            content="I understand your analytics question "
                    "using the available conversation context."
        )

    fake_llm = RunnableLambda(mock_llm)

    # Create graph with memory.
    graph = create_analytics_graph(fake_llm)

    config = {
        "configurable": {
            "thread_id": "customer-churn-session"
        }
    }

    print("Memory-enabled graph initialization: PASS")

    # FIRST CONVERSATION TURN.
    initial_state = create_initial_state(
        user_question="Why are customers churning?",
        dataset_path="data/sample/customer_churn.csv"
    )

    first_result = graph.invoke(
        initial_state,
        config=config
    )

    assert first_result["user_question"] == (
        "Why are customers churning?"
    )

    assert len(first_result["messages"]) == 2

    print("First conversation turn: PASS")

    # SECOND CONVERSATION TURN.
    # Only send the new question; preserve the existing state.
    second_result = graph.invoke(
        {
            "user_question": "What about gender?"
        },
        config=config
    )

    assert second_result["user_question"] == (
        "What about gender?"
    )

    assert len(second_result["messages"]) == 4

    print("Second conversation turn: PASS")

    # Verify that previous messages reached the LLM.
    second_prompt = captured_prompts[1]

    previous_context = " ".join(
        str(message.content)
        for message in second_prompt
    )

    assert "Why are customers churning?" in previous_context

    print("Previous conversation retrieval: PASS")

    # Verify final state.
    assert second_result["final_response"]
    assert second_result["analysis_status"] == "planned"

    print("Conversation state preservation: PASS")

    print("\nCONVERSATION MEMORY: SUCCESS")
    print("=" * 60)


if __name__ == "__main__":
    main()
