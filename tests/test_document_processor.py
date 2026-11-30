
from langchain_core.documents import Document

from src.rag.document_processor import (
    create_dataset_documents,
    create_analytical_documents,
    normalize_documents,
    chunk_documents,
    process_documents,
)


def sample_dataset_documents():
    return create_dataset_documents(
        dataset_name="customer_churn.csv",
        dataset_id="customer_churn",
        dataset_metadata={
            "rows": 440833,
            "columns": 12,
            "description": "Customer information and churn behaviour.",
        },
        column_metadata=[
            {
                "name": "Age",
                "data_type": "numeric",
                "description": "Age of the customer.",
            },
            {
                "name": "Payment Delay",
                "data_type": "numeric",
                "description": "Number of days a customer delays payment.",
            },
            {
                "name": "Churn",
                "data_type": "categorical",
                "description": "Indicates whether the customer left.",
            },
        ],
    )


def test_dataset_document_creation():
    documents = sample_dataset_documents()

    assert len(documents) == 4

    assert documents[0].metadata["source_type"] == "dataset_metadata"
    assert documents[0].metadata["dataset_id"] == "customer_churn"

    print("Dataset and column document creation: PASS")


def test_analytical_document_creation():
    documents = create_analytical_documents([
        {
            "title": "Pearson Correlation",
            "content": (
                "Pearson correlation measures the strength and direction "
                "of a linear relationship between two numerical variables."
            ),
        },
        {
            "title": "Welch T-Test",
            "content": (
                "Welch's t-test compares the means of two independent "
                "groups without assuming equal variances."
            ),
        },
    ])

    assert len(documents) == 2
    assert documents[0].metadata["source_type"] == "analytical_documentation"

    print("Analytical documentation creation: PASS")


def test_document_normalization():
    documents = [
        Document(
            page_content="  Example analytical document.  ",
            metadata={
                "source": "test",
                "tags": ["statistics", "correlation"],
            },
        )
    ]

    normalized = normalize_documents(documents)

    assert len(normalized) == 1
    assert normalized[0].page_content == "Example analytical document."
    assert isinstance(normalized[0].metadata["tags"], str)

    print("Document normalization: PASS")


def test_document_chunking():
    long_text = " ".join(
        [
            "Statistical analysis helps understand dataset behaviour."
            for _ in range(100)
        ]
    )

    documents = [
        Document(
            page_content=long_text,
            metadata={
                "source_type": "analytical_documentation",
                "source": "statistics_guide",
                "document_type": "analytical_reference",
            },
        )
    ]

    chunks = chunk_documents(
        documents,
        chunk_size=200,
        chunk_overlap=40,
    )

    assert len(chunks) > 1

    for chunk in chunks:
        assert len(chunk.page_content) <= 200
        assert chunk.metadata["source"] == "statistics_guide"
        assert "chunk_index" in chunk.metadata

    print(f"Document chunking: PASS ({len(chunks)} chunks generated)")


def test_metadata_preservation():
    documents = sample_dataset_documents()

    chunks = process_documents(
        documents,
        chunk_size=150,
        chunk_overlap=20,
    )

    assert len(chunks) >= len(documents)

    dataset_ids = {
        chunk.metadata.get("dataset_id")
        for chunk in chunks
        if chunk.metadata.get("dataset_id")
    }

    assert "customer_churn" in dataset_ids

    column_names = {
        chunk.metadata.get("column_name")
        for chunk in chunks
        if chunk.metadata.get("column_name")
    }

    assert {"Age", "Payment Delay", "Churn"}.issubset(column_names)

    print("Chunk metadata preservation: PASS")


def test_invalid_inputs():
    try:
        create_dataset_documents(
            dataset_name="",
            dataset_metadata={},
            column_metadata=[],
            dataset_id="test",
        )
    except ValueError:
        pass
    else:
        raise AssertionError("Empty dataset name should fail.")

    try:
        chunk_documents(
            [Document(page_content="Example")],
            chunk_size=100,
            chunk_overlap=100,
        )
    except ValueError:
        pass
    else:
        raise AssertionError("Invalid chunk overlap should fail.")

    try:
        normalize_documents(["not a document"])
    except TypeError:
        pass
    else:
        raise AssertionError("Invalid document type should fail.")

    print("Invalid input handling: PASS")


if __name__ == "__main__":
    print("\n========== DOCUMENT PROCESSING TEST ==========\n")

    test_dataset_document_creation()
    test_analytical_document_creation()
    test_document_normalization()
    test_document_chunking()
    test_metadata_preservation()
    test_invalid_inputs()

    print("\nDOCUMENT PROCESSING: SUCCESS")
