
from types import SimpleNamespace
from unittest.mock import patch

from src.llm.client import (
    create_llm_client,
    LLMGenerationError
)


def main():

    print("\n" + "=" * 60)
    print("LLM RESPONSE GENERATION VALIDATION")
    print("=" * 60)

    llm = create_llm_client()

    print(f"Model: {llm.model}")
    print(f"Default token limit: {llm.max_output_tokens}")

    # Test successful response without an API call
    mock_response = SimpleNamespace(
        output_text="Test response generated successfully."
    )

    with patch.object(
        llm.client.responses,
        "create",
        return_value=mock_response
    ) as mock_create:

        response = llm.generate_response(
            system_prompt="You are a helpful assistant.",
            user_prompt="Explain EDA."
        )

        assert response == "Test response generated successfully."
        mock_create.assert_called_once()

    print("\nResponse generation: PASS")

    # Test empty response handling
    empty_response = SimpleNamespace(output_text="")

    with patch.object(
        llm.client.responses,
        "create",
        return_value=empty_response
    ):

        try:
            llm.generate_response(
                system_prompt="You are a helpful assistant.",
                user_prompt="Explain EDA."
            )

            raise AssertionError("Empty response was not detected.")

        except LLMGenerationError:
            print("Empty response handling: PASS")

    # Test invalid input validation
    try:
        llm.generate_response(
            system_prompt="",
            user_prompt="Explain EDA."
        )

        raise AssertionError("Empty system prompt was not detected.")

    except ValueError:
        print("Input validation: PASS")

    # Test invalid token limit
    try:
        llm.generate_response(
            system_prompt="You are helpful.",
            user_prompt="Explain EDA.",
            max_output_tokens=0
        )

        raise AssertionError("Invalid token limit was not detected.")

    except ValueError:
        print("Token limit validation: PASS")

    print("\nERROR HANDLING: PASS")
    print("LLM CLIENT VALIDATION: PASS")

    print("=" * 60)


if __name__ == "__main__":
    main()
