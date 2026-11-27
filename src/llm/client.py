
from openai import (
    OpenAI,
    AuthenticationError,
    RateLimitError,
    APIConnectionError,
    NotFoundError,
    BadRequestError,
    APIStatusError,
)

from src.llm.config import get_llm_config


class LLMGenerationError(Exception):
    """Raised when LLM response generation fails."""


class LLMClient:
    """Reusable client for interacting with OpenAI models."""

    def __init__(self):

        config = get_llm_config()

        self.model = config["model"]
        self.max_output_tokens = config["max_output_tokens"]

        self.client = OpenAI(
            api_key=config["api_key"]
        )

    def generate_response(
        self,
        system_prompt: str,
        user_prompt: str,
        max_output_tokens: int | None = None
    ) -> str:
        """Generate and validate an LLM response."""

        if not system_prompt.strip():
            raise ValueError("System prompt cannot be empty.")

        if not user_prompt.strip():
            raise ValueError("User prompt cannot be empty.")

        token_limit = (
            max_output_tokens
            if max_output_tokens is not None
            else self.max_output_tokens
        )

        if not isinstance(token_limit, int) or token_limit <= 0:
            raise ValueError(
                "max_output_tokens must be a positive integer."
            )

        try:
            response = self.client.responses.create(
                model=self.model,
                instructions=system_prompt,
                input=user_prompt,
                max_output_tokens=token_limit
            )

            output = response.output_text

            if not output or not output.strip():
                raise LLMGenerationError(
                    "The model returned an empty response."
                )

            return output.strip()

        except LLMGenerationError:
            raise

        except AuthenticationError as error:
            raise LLMGenerationError(
                "Authentication failed. Check your API key."
            ) from error

        except RateLimitError as error:
            raise LLMGenerationError(
                "API rate limit or quota exceeded. "
                "Check your API usage and billing."
            ) from error

        except NotFoundError as error:
            raise LLMGenerationError(
                f"Model '{self.model}' was not found or is unavailable."
            ) from error

        except APIConnectionError as error:
            raise LLMGenerationError(
                "Could not connect to OpenAI. Check your internet."
            ) from error

        except BadRequestError as error:
            raise LLMGenerationError(
                f"Invalid API request: {error.message}"
            ) from error

        except APIStatusError as error:
            raise LLMGenerationError(
                f"OpenAI API returned status {error.status_code}."
            ) from error


def create_llm_client() -> LLMClient:
    """Create and return a reusable LLM client."""

    return LLMClient()
