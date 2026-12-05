
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

from src.llm.config import get_llm_config


class LangChainClient:
    """Reusable LangChain interface for OpenAI models."""

    def __init__(self):
        config = get_llm_config()

        self.model_name = config["model"]

        self.llm = ChatOpenAI(
            model=self.model_name,
            api_key=config["api_key"]
        )

    def generate_response(
        self,
        system_prompt: str,
        user_prompt: str
    ) -> str:
        """Generate a response using LangChain."""

        if not isinstance(system_prompt, str) or not system_prompt.strip():
            raise ValueError("System prompt cannot be empty.")

        if not isinstance(user_prompt, str) or not user_prompt.strip():
            raise ValueError("User prompt cannot be empty.")

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt)
        ]

        response = self.llm.invoke(messages)

        content = response.content

        if not isinstance(content, str) or not content.strip():
            raise ValueError(
                "LangChain returned an empty or invalid response."
            )

        return content.strip()


def create_langchain_client() -> LangChainClient:
    """Initialize and return a LangChain client."""

    return LangChainClient()
