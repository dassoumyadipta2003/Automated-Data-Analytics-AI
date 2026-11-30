
from src.rag.architecture import (
    RAG_SOURCES,
    RAG_PIPELINE,
    RAG_RETRIEVAL_CONFIG,
    get_rag_architecture,
    validate_rag_architecture,
)


def test_rag_sources():
    source_types = {
        source.source_type for source in RAG_SOURCES
    }

    expected_sources = {
        "dataset_metadata",
        "column_metadata",
        "analytical_documentation",
        "user_documentation",
    }

    assert expected_sources.issubset(source_types)
    print("RAG source definitions: PASS")


def test_rag_pipeline():
    stage_names = {
        stage.name for stage in RAG_PIPELINE
    }

    expected_stages = {
        "document_collection",
        "document_processing",
        "document_chunking",
        "embedding_generation",
        "vector_storage",
        "semantic_retrieval",
        "context_injection",
        "response_generation",
    }

    assert expected_stages.issubset(stage_names)
    print("RAG pipeline stages: PASS")


def test_retrieval_configuration():
    assert RAG_RETRIEVAL_CONFIG["top_k"] > 0
    assert RAG_RETRIEVAL_CONFIG["similarity_search"] is True
    assert RAG_RETRIEVAL_CONFIG["dataset_scoped_retrieval"] is True
    assert RAG_RETRIEVAL_CONFIG["metadata_filtering"] is True

    print("RAG retrieval configuration: PASS")


def test_architecture_validation():
    assert validate_rag_architecture() is True
    print("RAG architecture validation: PASS")


def test_architecture_inspection():
    architecture = get_rag_architecture()

    assert "sources" in architecture
    assert "pipeline" in architecture
    assert "retrieval_config" in architecture
    assert "rules" in architecture

    print("RAG architecture inspection: PASS")


if __name__ == "__main__":
    print("\n========== RAG ARCHITECTURE TEST ==========\n")

    test_rag_sources()
    test_rag_pipeline()
    test_retrieval_configuration()
    test_architecture_validation()
    test_architecture_inspection()

    print("\nRAG ARCHITECTURE: SUCCESS")
