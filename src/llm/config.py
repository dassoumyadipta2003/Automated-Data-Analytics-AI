
import os

from dotenv import load_dotenv

load_dotenv()


def get_llm_config():
    """Load and validate LLM configuration."""

    api_key = os.getenv("OPENAI_API_KEY")
    model = os.getenv("OPENAI_MODEL", "gpt-6-luna").strip()

    max_output_tokens = os.getenv(
        "OPENAI_MAX_OUTPUT_TOKENS", "500"
    )

    if not api_key or api_key == "your_openai_api_key_here":
        raise ValueError(
            "OPENAI_API_KEY is missing. "
            "Configure it in your .env file."
        )

    if not model:
        raise ValueError("OPENAI_MODEL cannot be empty.")

    try:
        max_output_tokens = int(max_output_tokens)
    except ValueError:
        raise ValueError(
            "OPENAI_MAX_OUTPUT_TOKENS must be an integer."
        )

    if max_output_tokens <= 0:
        raise ValueError(
            "OPENAI_MAX_OUTPUT_TOKENS must be greater than zero."
        )

    return {
        "api_key": api_key,
        "model": model,
        "max_output_tokens": max_output_tokens
    }
