
from src.llm.client import (
    create_llm_client,
    LLMGenerationError
)

from src.llm.prompts import SYSTEM_PROMPT


def main():

    print("\n" + "=" * 60)
    print("OPENAI LLM CONNECTION TEST")
    print("=" * 60)

    try:
        llm = create_llm_client()

        print(f"Configured model: {llm.model}")
        print("\nSending test request to OpenAI...")

        response = llm.generate_response(
            system_prompt=SYSTEM_PROMPT,
            user_prompt="Reply with exactly: OpenAI connection successful!",
            max_output_tokens=50
        )

        print("\nLLM RESPONSE:")
        print(response)

        print("\n" + "=" * 60)
        print("OPENAI API CONNECTION: SUCCESS")
        print(f"Model used: {llm.model}")
        print("=" * 60)

    except LLMGenerationError as error:
        print("\nOPENAI API CONNECTION: FAILED")
        print(error)


if __name__ == "__main__":
    main()
