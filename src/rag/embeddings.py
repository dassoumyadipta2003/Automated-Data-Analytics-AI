
"""
Local embedding generation for the analytics chatbot.

Uses HuggingFace Sentence Transformers.
No paid OpenAI embedding API calls are required.
"""

from typing import Sequence

from sentence_transformers import SentenceTransformer


class EmbeddingGenerator:
    """Generate vector embeddings for RAG documents."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    ):
        if not model_name.strip():
            raise ValueError("Embedding model name cannot be empty.")

        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

    def generate_embeddings(
        self,
        texts: Sequence[str],
    ) -> list[list[float]]:
        """Convert a collection of texts into vector embeddings."""

        if isinstance(texts, str):
            raise TypeError("Texts must be a sequence, not a single string.")

        if not texts:
            raise ValueError("Text collection cannot be empty.")

        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("All texts must be non-empty strings.")

        embeddings = self.model.encode(
            list(texts),
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        return embeddings.tolist()

    def generate_embedding(self, text: str) -> list[float]:
        """Generate an embedding for one text."""

        if not isinstance(text, str) or not text.strip():
            raise ValueError("Input text cannot be empty.")

        embedding = self.model.encode(
            text,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        return embedding.tolist()

    def get_embedding_dimension(self) -> int:
        """Return the embedding vector dimension."""

        return self.model.get_embedding_dimension()


def create_embedding_generator() -> EmbeddingGenerator:
    """Create the project's default embedding generator."""

    return EmbeddingGenerator()
