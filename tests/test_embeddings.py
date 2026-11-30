
from src.rag.embeddings import create_embedding_generator


def main():
    print("\n========== EMBEDDING GENERATION TEST ==========\n")

    generator = create_embedding_generator()

    print(f"Embedding model: {generator.model_name}")

    # Example dataset metadata and analytical documentation
    documents = [
        """
        Customer Churn Dataset.
        Contains customer information, age, tenure, usage frequency,
        subscription type, payment delay and churn status.
        """,
        """
        Pearson Correlation.
        Measures the strength and direction of a linear relationship
        between two numerical variables.
        """,
        """
        Welch's T-Test.
        Compares the means of two independent groups without assuming
        equal population variances.
        """,
    ]

    # Generate embeddings
    embeddings = generator.generate_embeddings(documents)

    # Validate output
    assert len(embeddings) == len(documents)

    dimension = generator.get_embedding_dimension()

    assert dimension == 384

    for embedding in embeddings:
        assert len(embedding) == dimension
        assert all(isinstance(value, float) for value in embedding)

    print(f"Documents embedded: {len(embeddings)}")
    print(f"Embedding dimension: {dimension}")
    print("Batch embedding generation: PASS")

    # Test individual embedding
    single_embedding = generator.generate_embedding(
        "Analyze customer churn using statistical methods."
    )

    assert len(single_embedding) == dimension

    print("Single embedding generation: PASS")

    print("\nEMBEDDING GENERATION: SUCCESS")


if __name__ == "__main__":
    main()
