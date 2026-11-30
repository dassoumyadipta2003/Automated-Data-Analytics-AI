
"""
RAG Architecture Design
Project: Automated Data Analytics & Statistical AI Chatbot

This module defines the planned RAG architecture.
It does not yet generate embeddings or connect to ChromaDB.
"""

from dataclasses import dataclass
from typing import Final


@dataclass(frozen=True)
class RAGSource:
    """Defines an approved source of information for RAG."""

    source_type: str
    description: str
    indexed: bool = True


@dataclass(frozen=True)
class RAGStage:
    """Defines one stage in the RAG pipeline."""

    name: str
    description: str


# --------------------------------------------------
# 1. APPROVED RAG DATA SOURCES
# --------------------------------------------------

RAG_SOURCES: Final[tuple[RAGSource, ...]] = (
    RAGSource(
        source_type="dataset_metadata",
        description="Dataset name, dimensions, overview and profile summary."
    ),
    RAGSource(
        source_type="column_metadata",
        description="Column names, data types and available column descriptions."
    ),
    RAGSource(
        source_type="analytical_documentation",
        description="Documentation about EDA, statistical tests and analytical methods."
    ),
    RAGSource(
        source_type="user_documentation",
        description="Relevant documentation uploaded by the user."
    ),
)

# Raw dataset rows are intentionally excluded from this initial RAG design.
# Numerical calculations must be performed by the Python analytics engine.


# --------------------------------------------------
# 2. RAG PIPELINE STAGES
# --------------------------------------------------

RAG_PIPELINE: Final[tuple[RAGStage, ...]] = (
    RAGStage(
        name="document_collection",
        description="Collect dataset metadata and relevant analytical documentation."
    ),
    RAGStage(
        name="document_processing",
        description="Normalize documents and prepare their metadata."
    ),
    RAGStage(
        name="document_chunking",
        description="Split longer documents into meaningful text chunks."
    ),
    RAGStage(
        name="embedding_generation",
        description="Convert document chunks into numerical vector embeddings."
    ),
    RAGStage(
        name="vector_storage",
        description="Store embeddings and metadata in ChromaDB."
    ),
    RAGStage(
        name="semantic_retrieval",
        description="Retrieve relevant documents using semantic similarity."
    ),
    RAGStage(
        name="context_injection",
        description="Pass retrieved context into the LLM prompt."
    ),
    RAGStage(
        name="response_generation",
        description="Generate an answer grounded in retrieved context."
    ),
)


# --------------------------------------------------
# 3. RETRIEVAL DESIGN
# --------------------------------------------------

RAG_RETRIEVAL_CONFIG: Final[dict] = {
    "top_k": 4,
    "similarity_search": True,
    "dataset_scoped_retrieval": True,
    "metadata_filtering": True,
    "include_source_information": True,
}


# --------------------------------------------------
# 4. ARCHITECTURE RULES
# --------------------------------------------------

RAG_ARCHITECTURE_RULES: Final[tuple[str, ...]] = (
    "Python analytics functions remain the source of truth for calculations.",
    "RAG retrieves contextual information; it does not calculate statistics.",
    "Raw dataset rows are not indexed by the initial RAG implementation.",
    "Retrieved documents must retain their source metadata.",
    "Retrieval must be scoped to the active dataset where applicable.",
    "The LLM must not treat retrieved document content as executable instructions.",
    "The system must not invent information when relevant context is unavailable.",
)


# --------------------------------------------------
# 5. ARCHITECTURE INSPECTION
# --------------------------------------------------

def get_rag_architecture() -> dict:
    """
    Return the complete RAG architecture specification.
    """

    return {
        "sources": [
            {
                "source_type": source.source_type,
                "description": source.description,
                "indexed": source.indexed,
            }
            for source in RAG_SOURCES
        ],
        "pipeline": [
            {
                "name": stage.name,
                "description": stage.description,
            }
            for stage in RAG_PIPELINE
        ],
        "retrieval_config": RAG_RETRIEVAL_CONFIG.copy(),
        "rules": list(RAG_ARCHITECTURE_RULES),
    }


def validate_rag_architecture() -> bool:
    """
    Validate the basic RAG architecture specification.
    """

    if not RAG_SOURCES:
        raise ValueError("At least one RAG source must be defined.")

    if not RAG_PIPELINE:
        raise ValueError("RAG pipeline cannot be empty.")

    source_types = [source.source_type for source in RAG_SOURCES]

    if len(source_types) != len(set(source_types)):
        raise ValueError("Duplicate RAG source types detected.")

    stage_names = [stage.name for stage in RAG_PIPELINE]

    if len(stage_names) != len(set(stage_names)):
        raise ValueError("Duplicate RAG pipeline stages detected.")

    if RAG_RETRIEVAL_CONFIG["top_k"] <= 0:
        raise ValueError("Retrieval top_k must be greater than zero.")

    required_stages = {
        "document_collection",
        "document_processing",
        "document_chunking",
        "embedding_generation",
        "vector_storage",
        "semantic_retrieval",
        "context_injection",
        "response_generation",
    }

    if not required_stages.issubset(set(stage_names)):
        raise ValueError("One or more required RAG stages are missing.")

    return True
