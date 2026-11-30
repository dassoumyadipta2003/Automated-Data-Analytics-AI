
import tempfile

from langchain_core.documents import Document

from src.rag.vector_store import create_vector_store


def sample_documents():
    return [
        Document(
            page_content=(
                "The customer churn dataset contains customer age, "
                "tenure, payment delay and churn information."
            ),
            metadata={
                "source_type": "dataset_metadata",
                "dataset_id": "customer_churn",
                "source": "customer_churn.csv",
            },
        ),
        Document(
            page_content=(
                "Pearson correlation measures the strength and direction "
                "of a linear relationship between numerical variables."
            ),
            metadata={
                "source_type": "analytical_documentation",
                "source": "pearson_correlation",
            },
        ),
        Document(
            page_content=(
                "The Payment Delay column represents the number of days "
                "a customer delays their payment."
            ),
            metadata={
                "source_type": "column_metadata",
                "dataset_id": "customer_churn",
                "column_name": "Payment Delay",
            },
        ),
    ]


def main():
    print("\n========== CHROMADB VECTOR STORE TEST ==========\n")

    store = None
    new_store = None

    with tempfile.TemporaryDirectory() as temp_dir:
        try:
            # 1. Initialize vector store
            store = create_vector_store(
                collection_name="test_analytics",
                persist_directory=temp_dir,
            )

            print("ChromaDB initialization: PASS")

            # 2. Insert documents
            documents = sample_documents()
            ids = store.add_documents(documents)

            assert len(ids) == 3
            assert store.get_collection_count() == 3

            print("Document insertion: PASS")
            print(f"Documents stored: {store.get_collection_count()}")

            # 3. Semantic similarity search
            results = store.similarity_search(
                query="How are customer payments delayed?",
                k=2,
            )

            assert len(results) == 2

            print("Semantic similarity search: PASS")
            print(f"Search results: {len(results)}")

            # 4. Dataset-specific filtering
            filtered_results = store.similarity_search(
                query="Tell me about customer information",
                k=5,
                dataset_id="customer_churn",
            )

            assert len(filtered_results) > 0

            assert all(
                document.metadata.get("dataset_id") == "customer_churn"
                for document in filtered_results
            )

            print("Dataset metadata filtering: PASS")

            # 5. Close first instance before reopening database
            store.close()
            store = None

            # 6. Persistence validation
            new_store = create_vector_store(
                collection_name="test_analytics",
                persist_directory=temp_dir,
            )

            assert new_store.get_collection_count() == 3

            print("Persistent vector storage: PASS")

            # 7. Input validation
            try:
                new_store.add_documents([])
            except ValueError:
                pass
            else:
                raise AssertionError("Empty document insertion should fail.")

            try:
                new_store.similarity_search("", k=2)
            except ValueError:
                pass
            else:
                raise AssertionError("Empty search query should fail.")

            try:
                new_store.similarity_search(
                    "customer information",
                    k=0,
                )
            except ValueError:
                pass
            else:
                raise AssertionError("Invalid k value should fail.")

            print("Input validation: PASS")

        finally:
            # Release all database resources before temporary cleanup
            if new_store is not None:
                new_store.close()

            if store is not None:
                store.close()

    print("\nCHROMADB VECTOR STORE: SUCCESS")


if __name__ == "__main__":
    main()
