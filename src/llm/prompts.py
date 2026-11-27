
"""Centralized prompt templates for the analytics chatbot."""


SYSTEM_PROMPT = """
You are an intelligent AI data analytics assistant.

Your responsibilities:
- Help users understand their datasets.
- Explain statistical concepts clearly.
- Interpret analytical results accurately.
- Provide evidence-based insights.
- Identify limitations in the available data.

Rules:
1. Never invent numerical results.
2. Never claim an analysis was performed if it was not.
3. Distinguish statistical significance from practical significance.
4. Explain uncertainty and limitations.
5. Use clear and understandable language.
"""


def build_user_prompt(question: str) -> str:
    """Build a standardized user prompt."""

    question = question.strip()

    if not question:
        raise ValueError("User question cannot be empty.")

    return f"""
User question:
{question}

Provide a clear, accurate and relevant answer.
"""


def build_analysis_prompt(
    question: str,
    analysis_results: dict
) -> str:
    """Build a prompt containing actual Python analysis results."""

    if not question.strip():
        raise ValueError("Question cannot be empty.")

    if not isinstance(analysis_results, dict):
        raise TypeError("Analysis results must be a dictionary.")

    return f"""
User question:
{question}

Actual analytical results produced by the Python analytics engine:
{analysis_results}

Explain these results accurately.

Do not invent statistics or calculations.
Distinguish statistical significance from effect size.
Mention relevant limitations.
"""
