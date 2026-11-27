
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from src.llm.chains import (
    create_question_understanding_chain,
    create_analysis_explanation_chain,
    prepare_analysis_results
)


def main():

    print("\n" + "=" * 60)
    print("LANGCHAIN CHAINS AND PROMPT PIPELINES TEST")
    print("=" * 60)

    received_messages = []

    # Simulated LLM: records prompts and returns a test response.
    def mock_llm(messages):

        received_messages.append(messages)

        return AIMessage(
            content="Mock analytical response generated successfully."
        )

    fake_llm = RunnableLambda(mock_llm)

    # Test 1: Question understanding chain
    question_chain = create_question_understanding_chain(
        fake_llm
    )

    question_result = question_chain.invoke({
        "question": "Why are customers churning?"
    })

    assert question_result == (
        "Mock analytical response generated successfully."
    )

    assert len(received_messages) == 1

    print("Question understanding chain: PASS")

    # Test 2: Prepare actual analysis results
    analysis_results = {
        "correlation": 0.72,
        "p_value": 0.001,
        "effect_strength": "large"
    }

    formatted_results = prepare_analysis_results(
        analysis_results
    )

    assert '"correlation": 0.72' in formatted_results

    print("Analysis results formatting: PASS")

    # Test 3: Analysis explanation chain
    explanation_chain = create_analysis_explanation_chain(
        fake_llm
    )

    explanation = explanation_chain.invoke({
        "question": "Explain the correlation.",
        "analysis_results": formatted_results
    })

    assert explanation == (
        "Mock analytical response generated successfully."
    )

    assert len(received_messages) == 2

    print("Analysis explanation chain: PASS")

    # Test 4: Invalid analysis results
    try:

        prepare_analysis_results(["invalid", "results"])

        raise AssertionError(
            "Invalid analysis results were not rejected."
        )

    except TypeError:
        print("Analysis results validation: PASS")

    print("\nCHAIN PIPELINE VALIDATION: SUCCESS")
    print("=" * 60)


if __name__ == "__main__":
    main()
