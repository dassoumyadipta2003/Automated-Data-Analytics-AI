
"""
Document processing and chunking for the analytics chatbot.

Prepares dataset metadata and analytical documentation
for embedding generation and vector database storage.
"""

import json
from typing import Any, Sequence

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


DEFAULT_CHUNK_SIZE = 500
DEFAULT_CHUNK_OVERLAP = 80


def _format_metadata(metadata: dict[str, Any]) -> str:
    """Convert metadata into readable text."""

    lines = []

    for key, value in metadata.items():
        if value is None:
            continue

        if isinstance(value, (dict, list, tuple)):
            value = json.dumps(value, ensure_ascii=False, default=str)

        lines.append(f"{key}: {value}")

    return "\n".join(lines)


def _prepare_metadata_value(value: Any) -> str | int | float | bool:
    """Convert metadata values into simple serializable values."""

    if isinstance(value, (str, int, float, bool)):
        return value

    if value is None:
        return ""

    return json.dumps(value, ensure_ascii=False, default=str)


def create_dataset_documents(
    dataset_name: str,
    dataset_metadata: dict[str, Any],
    column_metadata: Sequence[dict[str, Any]],
    dataset_id: str,
) -> list[Document]:
    """
    Create documents from dataset-level and column-level metadata.

    Each column receives its own document so that retrieval
    can identify relevant columns independently.
    """

    if not dataset_name.strip():
        raise ValueError("Dataset name cannot be empty.")

    if not dataset_id.strip():
        raise ValueError("Dataset ID cannot be empty.")

    if not isinstance(dataset_metadata, dict):
        raise TypeError("Dataset metadata must be a dictionary.")

    if isinstance(column_metadata, (str, bytes)):
        raise TypeError("Column metadata must be a sequence of dictionaries.")

    documents = []

    # Dataset-level document
    dataset_text = (
        f"Dataset Name: {dataset_name}\n"
        f"Dataset Information:\n"
        f"{_format_metadata(dataset_metadata)}"
    )

    documents.append(
        Document(
            page_content=dataset_text,
            metadata={
                "source_type": "dataset_metadata",
                "source": dataset_name,
                "dataset_id": dataset_id,
                "document_type": "dataset_overview",
            },
        )
    )

    # Individual column documents
    for column in column_metadata:
        if not isinstance(column, dict):
            raise TypeError("Each column metadata entry must be a dictionary.")

        column_name = column.get("name")

        if not isinstance(column_name, str) or not column_name.strip():
            raise ValueError("Every column must have a valid name.")

        column_text = (
            f"Dataset: {dataset_name}\n"
            f"Column Name: {column_name}\n"
            f"Column Information:\n"
            f"{_format_metadata(column)}"
        )

        documents.append(
            Document(
                page_content=column_text,
                metadata={
                    "source_type": "column_metadata",
                    "source": dataset_name,
                    "dataset_id": dataset_id,
                    "document_type": "column_description",
                    "column_name": column_name,
                },
            )
        )

    return documents


def create_analytical_documents(
    analytical_documents: Sequence[dict[str, str]],
) -> list[Document]:
    """
    Create documents from analytical documentation.

    Each entry must contain:
    - title
    - content
    """

    if isinstance(analytical_documents, (str, bytes)):
        raise TypeError("Analytical documents must be a sequence of dictionaries.")

    documents = []

    for item in analytical_documents:
        if not isinstance(item, dict):
            raise TypeError("Each analytical document must be a dictionary.")

        title = item.get("title")
        content = item.get("content")

        if not isinstance(title, str) or not title.strip():
            raise ValueError("Document title cannot be empty.")

        if not isinstance(content, str) or not content.strip():
            raise ValueError("Document content cannot be empty.")

        documents.append(
            Document(
                page_content=f"Title: {title}\n\n{content}",
                metadata={
                    "source_type": "analytical_documentation",
                    "source": title,
                    "document_type": "analytical_reference",
                },
            )
        )

    return documents


def normalize_documents(
    documents: Sequence[Document],
) -> list[Document]:
    """
    Validate documents and normalize their metadata.

    Returns new Document objects without modifying the originals.
    """

    if isinstance(documents, (str, bytes)):
        raise TypeError("Documents must be a sequence of Document objects.")

    normalized = []

    for document in documents:
        if not isinstance(document, Document):
            raise TypeError("Every item must be a LangChain Document.")

        content = document.page_content.strip()

        if not content:
            raise ValueError("Document content cannot be empty.")

        metadata = {
            key: _prepare_metadata_value(value)
            for key, value in document.metadata.items()
        }

        normalized.append(
            Document(
                page_content=content,
                metadata=metadata,
            )
        )

    return normalized


def chunk_documents(
    documents: Sequence[Document],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[Document]:
    """
    Split documents into smaller chunks while preserving metadata.
    """

    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than zero.")

    if chunk_overlap < 0:
        raise ValueError("Chunk overlap cannot be negative.")

    if chunk_overlap >= chunk_size:
        raise ValueError("Chunk overlap must be smaller than chunk size.")

    normalized_documents = normalize_documents(documents)

    if not normalized_documents:
        raise ValueError("Cannot chunk an empty document collection.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        add_start_index=True,
    )

    split_documents = splitter.split_documents(normalized_documents)

    # Add a chunk index while preserving original metadata.
    chunked_documents = []
    chunk_counts = {}

    for document in split_documents:
        source_key = (
            document.metadata.get("dataset_id", ""),
            document.metadata.get("source", ""),
            document.metadata.get("document_type", ""),
        )

        chunk_index = chunk_counts.get(source_key, 0)
        chunk_counts[source_key] = chunk_index + 1

        metadata = document.metadata.copy()
        metadata["chunk_index"] = chunk_index

        chunked_documents.append(
            Document(
                page_content=document.page_content,
                metadata=metadata,
            )
        )

    return chunked_documents


def process_documents(
    documents: Sequence[Document],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[Document]:
    """Run the complete document preparation and chunking pipeline."""

    return chunk_documents(
        documents=documents,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
