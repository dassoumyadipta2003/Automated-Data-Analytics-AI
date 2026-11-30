
import tempfile

from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from src.rag.vector_store import create_vector_store
from src.rag.retrieval import (
    retrieve_relevant_documents,
    format_retrieved_context,
    create_rag_chain,
    generate_rag_response,
    RAGPipeline,
    NO_CONTEXT_MESSAGE,
)


def sample_documents():
    return [
        Document(
            page_content=(
                "The Payment Delay column represents the number of "
                "days a customer delays their payment."
            ),
            metadata={
                "source": "customer_churn.csv",
                "source_type": "column_metadata",
                "dataset_id": "customer_churn",
                "column_name": "Payment Delay",
            },
        ),
        Document(
            page_content=(
                "Pearson correlation measures the strength and direction "
                "of a linear relationship between numerical variables."
            ),
            metadata={
                "source": "pearson_correlation",
                "source_type": "analytical_documentation",
            },
        ),
        Document(
            page_content=(
                "The Age column represents the customer's age in years."
            ),
            metadata={
                "source": "customer_churn.csv",
                "source_type": "column_metadata",
                "dataset_id": "customer_churn",
                "column_name": "Age",
            },
        ),
    ]


def create_mock_llm(captured_prompts):
    """Create a fake LLM that records its prompt without an API call."""

    def mock_response(prompt_value):
        prompt_text = prompt_value.to_string()
        captured_prompts.append(prompt_text)

        return AIMessage(
            content="The Payment Delay column represents delayed payments."
        )

    return RunnableLambda(mock_response)


def test_semantic_retrieval(store):
    results = retrieve_relevant_documents(
        vector_store=store,
        query="How many days do customers delay their payments?",
        k=2,
    )

    assert len(results) == 2

    print("Semantic document retrieval: PASS")


def test_dataset_filtering(store):
    results = retrieve_relevant_documents(
        vector_store=store,
        query="Tell me about customer information",
        k=5,
        dataset_id="customer_churn",
    )

    assert len(results) > 0

    assert all(
        document.metadata.get("dataset_id") == "customer_churn"
        for document in results
    )

    print("Dataset-specific retrieval: PASS")


def test_context_formatting():
    documents = sample_documents()

    context = format_retrieved_context(documents)

    assert "Payment Delay" in context
    assert "pearson_correlation" in context
    assert "Document 1" in context
    assert "Source type:" in context

    print("Retrieved context formatting: PASS")


def test_empty_context():
    context = format_retrieved_context([])

    assert context == NO_CONTEXT_MESSAGE

    print("Empty context handling: PASS")


def test_rag_chain_context_injection():
    captured_prompts = []

    mock_llm = create_mock_llm(captured_prompts)

    chain = create_rag_chain(mock_llm)

    response = chain.invoke({
        "question": "What is Payment Delay?",
        "retrieved_context": "Payment Delay represents delayed payment days.",
    })

    assert isinstance(response, str)
    assert response.strip()

    assert len(captured_prompts) == 1
    assert "Payment Delay" in captured_prompts[0]
    assert "delayed payment days" in captured_prompts[0]

    print("LLM context injection: PASS")


def test_rag_response_generation():
    captured_prompts = []

    mock_llm = create_mock_llm(captured_prompts)

    response = generate_rag_response(
        llm=mock_llm,
        question="What is Payment Delay?",
        documents=sample_documents(),
    )

    assert "Payment Delay" in response
    assert len(captured_prompts) == 1

    print("RAG response generation: PASS")


def test_complete_rag_pipeline(store):
    captured_prompts = []

    mock_llm = create_mock_llm(captured_prompts)

    pipeline = RAGPipeline(
        llm=mock_llm,
        vector_store=store,
        top_k=2,
    )

    result = pipeline.answer(
        question="Explain customer payment delays.",
        dataset_id="customer_churn",
    )

    assert result["question"] == "Explain customer payment delays."
    assert result["retrieved_count"] > 0
    assert len(result["retrieved_documents"]) > 0
    assert result["retrieved_context"]
    assert result["response"].strip()

    assert all(
        document.metadata.get("dataset_id") == "customer_churn"
        for document in result["retrieved_documents"]
    )

    assert len(captured_prompts) == 1

    print("Complete RAG pipeline: PASS")


def test_invalid_inputs(store):
    try:
        retrieve_relevant_documents(
            vector_store=store,
            query="",
        )
    except ValueError:
        pass
    else:
        raise AssertionError("Empty retrieval query should fail.")

    try:
        format_retrieved_context(["invalid document"])
    except TypeError:
        pass
    else:
        raise AssertionError("Invalid document type should fail.")

    captured_prompts = []
    mock_llm = create_mock_llm(captured_prompts)

    try:
        generate_rag_response(
            llm=mock_llm,
            question="",
            documents=[],
        )
    except ValueError:
        pass
    else:
        raise AssertionError("Empty user question should fail.")

    print("Invalid input handling: PASS")


def main():
    print("\n========== RAG RETRIEVAL TEST ==========\n")

    store = None

    with tempfile.TemporaryDirectory() as temp_dir:
        try:
            store = create_vector_store(
                collection_name="test_retrieval",
                persist_directory=temp_dir,
            )

            store.add_documents(sample_documents())

            test_semantic_retrieval(store)
            test_dataset_filtering(store)
            test_context_formatting()
            test_empty_context()
            test_rag_chain_context_injection()
            test_rag_response_generation()
            test_complete_rag_pipeline(store)
            test_invalid_inputs(store)

        finally:
            if store is not None:
                store.close()

    print("\nRAG RETRIEVAL: SUCCESS")


if __name__ == "__main__":
    main()
    
