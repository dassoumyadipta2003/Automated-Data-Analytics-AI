
"""
ChromaDB vector storage for the analytics chatbot.

Uses the existing local HuggingFace EmbeddingGenerator.
Stores document chunks and their embeddings persistently.
"""

from pathlib import Path
from uuid import uuid4
from typing import Sequence

from langchain_core.documents import Document
from langchain_chroma import Chroma

from src.rag.embeddings import create_embedding_generator


DEFAULT_COLLECTION_NAME = "analytics_knowledge"
DEFAULT_PERSIST_DIRECTORY = "data/vector_db"


class LocalEmbeddingAdapter:
    """Adapt our EmbeddingGenerator to LangChain's embedding interface."""

    def __init__(self):
        self.generator = create_embedding_generator()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.generator.generate_embeddings(texts)

    def embed_query(self, text: str) -> list[float]:
        return self.generator.generate_embedding(text)


class ChromaVectorStore:
    """Manage persistent vector storage and semantic search."""

    def __init__(
        self,
        collection_name: str = DEFAULT_COLLECTION_NAME,
        persist_directory: str = DEFAULT_PERSIST_DIRECTORY,
    ):
        if not isinstance(collection_name, str) or not collection_name.strip():
            raise ValueError("Collection name cannot be empty.")

        if not isinstance(persist_directory, str) or not persist_directory.strip():
            raise ValueError("Persistence directory cannot be empty.")

        self.collection_name = collection_name
        self.persist_directory = str(Path(persist_directory))

        Path(self.persist_directory).mkdir(
            parents=True,
            exist_ok=True,
        )

        self.embedding_function = LocalEmbeddingAdapter()

        self.vector_store = Chroma(
            collection_name=self.collection_name,
            embedding_function=self.embedding_function,
            persist_directory=self.persist_directory,
        )

        self._closed = False

    def add_documents(
        self,
        documents: Sequence[Document],
    ) -> list[str]:
        """Generate embeddings and store documents in ChromaDB."""

        if self._closed:
            raise RuntimeError("Vector store is closed.")

        if isinstance(documents, (str, bytes)):
            raise TypeError("Documents must be a sequence of Document objects.")

        if not documents:
            raise ValueError("Document collection cannot be empty.")

        for document in documents:
            if not isinstance(document, Document):
                raise TypeError("Every item must be a LangChain Document.")

            if not isinstance(document.page_content, str) or not document.page_content.strip():
                raise ValueError("Document content cannot be empty.")

        document_ids = [str(uuid4()) for _ in documents]

        self.vector_store.add_documents(
            documents=list(documents),
            ids=document_ids,
        )

        return document_ids

    def similarity_search(
        self,
        query: str,
        k: int = 4,
        dataset_id: str | None = None,
    ) -> list[Document]:
        """Retrieve semantically similar documents."""

        if self._closed:
            raise RuntimeError("Vector store is closed.")

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Search query cannot be empty.")

        if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
            raise ValueError("Number of results must be a positive integer.")

        search_filter = None

        if dataset_id is not None:
            if not isinstance(dataset_id, str) or not dataset_id.strip():
                raise ValueError("Dataset ID cannot be empty.")

            search_filter = {"dataset_id": dataset_id}

        return self.vector_store.similarity_search(
            query=query,
            k=k,
            filter=search_filter,
        )

    def get_collection_count(self) -> int:
        """Return the number of stored documents."""

        if self._closed:
            raise RuntimeError("Vector store is closed.")

        return self.vector_store._collection.count()

    def delete_collection(self) -> None:
        """Delete the current collection."""

        if self._closed:
            raise RuntimeError("Vector store is closed.")

        self.vector_store.delete_collection()

    def close(self) -> None:
        """Close the underlying ChromaDB client and release resources."""

        if self._closed:
            return

        self.vector_store._client.close()
        self._closed = True

    def __enter__(self):
        if self._closed:
            raise RuntimeError("Vector store is closed.")

        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


def create_vector_store(
    collection_name: str = DEFAULT_COLLECTION_NAME,
    persist_directory: str = DEFAULT_PERSIST_DIRECTORY,
) -> ChromaVectorStore:
    """Create the project's ChromaDB vector store."""

    return ChromaVectorStore(
        collection_name=collection_name,
        persist_directory=persist_directory,
    )
