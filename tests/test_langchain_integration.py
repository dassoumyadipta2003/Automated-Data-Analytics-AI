
from unittest.mock import MagicMock, patch

from langchain_core.messages import AIMessage

from src.llm.langchain_client import create_langchain_client


def main():

    print("\n" + "=" * 60)
    print("LANGCHAIN INTEGRATION TEST")
    print("=" * 60)

    client = create_langchain_client()

    print(f"Configured model: {client.model_name}")
    print("LangChain client initialization: PASS")

    # Mock the LLM response without modifying ChatOpenAI itself.
    mock_response = AIMessage(
        content="LangChain response generated successfully."
    )

    with patch.object(
        client,
        "llm",
        MagicMock()
    ) as mock_llm:

        mock_llm.invoke.return_value = mock_response

        response = client.generate_response(
            system_prompt="You are a data analytics assistant.",
            user_prompt="Explain exploratory data analysis."
        )

        assert response == "LangChain response generated successfully."
        mock_llm.invoke.assert_called_once()

    print("LangChain response generation: PASS")

    # Test empty system prompt
    try:
        client.generate_response(
            system_prompt="",
            user_prompt="Explain EDA."
        )

        raise AssertionError("Empty prompt was not rejected.")

    except ValueError:
        print("Empty prompt validation: PASS")

    # Test empty user prompt
    try:
        client.generate_response(
            system_prompt="You are helpful.",
            user_prompt=""
        )

        raise AssertionError("Empty user prompt was not rejected.")

    except ValueError:
        print("User prompt validation: PASS")

    print("\nLANGCHAIN INTEGRATION: SUCCESS")
    print("=" * 60)


if __name__ == "__main__":
    main()
