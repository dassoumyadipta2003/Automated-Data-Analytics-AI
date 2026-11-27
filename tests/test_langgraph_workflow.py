
"""Tests for LangGraph conditional routing."""

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from src.agents.state import create_initial_state
from src.agents.workflow import (
    create_analytics_graph,
    classify_question
)


def main():

    print("\n" + "=" * 60)
    print("LANGGRAPH CONDITIONAL ROUTING VALIDATION")
    print("=" * 60)

    # Test 1: Question classification.
    test_questions = {
        "Is age correlated with spending?": "statistics",
        "Show me the distribution of customer ages.": "eda",
        "How many missing values are there?": "profiling",
        "Clean the missing values in my dataset.": "cleaning",
        "What can you do?": "general"
    }

    for question, expected_type in test_questions.items():

        actual_type = classify_question(question)

        assert actual_type == expected_type, (
            f"Expected {expected_type}, got {actual_type}"
        )

    print("Question classification: PASS")

    # Test 2: Create a mocked LLM.
    def mock_llm(prompt_value):

        return AIMessage(
            content="The user's question has been interpreted."
        )

    fake_llm = RunnableLambda(mock_llm)

    # Test 3: Build the graph.
    graph = create_analytics_graph(fake_llm)

    print("Conditional graph compilation: PASS")

    # Test 4: Verify all workflow routes.
    for question, expected_type in test_questions.items():

        initial_state = create_initial_state(
            user_question=question,
            dataset_path="data/sample/customer_churn.csv"
        )

        result = graph.invoke(initial_state)

        assert result["analysis_type"] == expected_type
        assert result["analysis_status"] == "planned"
        assert result["final_response"]

        assert expected_type in result["final_response"]

    print("EDA routing: PASS")
    print("Statistical routing: PASS")
    print("Profiling routing: PASS")
    print("Cleaning routing: PASS")
    print("General assistance routing: PASS")

    print("\nCONDITIONAL ROUTING: SUCCESS")
    print("=" * 60)


if __name__ == "__main__":
    main()
