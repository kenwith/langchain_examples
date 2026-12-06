"""Example: Async embeddings with OllamaEmbeddings and cosine similarity scoring.

This example demonstrates how to use OllamaEmbeddings asynchronously to
generate embeddings for a set of documents and a query, and then rank the
documents by cosine similarity to the query.

The example uses the `langchain_ollama` integration and requires a local
Ollama server running with an embedding model available (e.g.
`nomic-embed-text`). The model name can be overridden with the
`OLLAMA_EMBEDDING_MODEL` environment variable.
"""

import asyncio
import os

import numpy as np

from langchain_ollama import OllamaEmbeddings


async def embed_documents(embeddings: OllamaEmbeddings, texts: list[str]) -> list[list[float]]:
    """Embed a list of documents asynchronously.

    Args:
        embeddings: The OllamaEmbeddings instance.
        texts: The list of document texts to embed.

    Returns:
        A list of embedding vectors.
    """
    return await embeddings.aembed_documents(texts)


async def embed_query(embeddings: OllamaEmbeddings, query: str) -> list[float]:
    """Embed a query asynchronously.

    Args:
        embeddings: The OllamaEmbeddings instance.
        query: The query text to embed.

    Returns:
        The query embedding vector.
    """
    return await embeddings.aembed_query(query)


def cosine_similarity(vector_a: list[float], vector_b: list[float]) -> float:
    """Compute the cosine similarity between two vectors.

    Args:
        vector_a: The first vector.
        vector_b: The second vector.

    Returns:
        The cosine similarity score between -1 and 1.
    """
    a = np.array(vector_a)
    b = np.array(vector_b)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


async def rank_documents_by_similarity(
    embeddings: OllamaEmbeddings,
    query: str,
    documents: list[str],
) -> list[tuple[float, str]]:
    """Rank documents by cosine similarity to a query.

    Args:
        embeddings: The OllamaEmbeddings instance.
        query: The query text.
        documents: The list of document texts.

    Returns:
        A list of (similarity, document) tuples sorted by descending similarity.
    """
    query_embedding = await embed_query(embeddings, query)
    document_embeddings = await embed_documents(embeddings, documents)

    scored = [
        (cosine_similarity(query_embedding, doc_embedding), doc)
        for doc_embedding, doc in zip(document_embeddings, documents)
    ]
    return sorted(scored, key=lambda x: x[0], reverse=True)


async def main() -> None:
    """Run the async Ollama embeddings example."""
    model_name = os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text")
    embeddings = OllamaEmbeddings(model=model_name)

    query = "What is the capital of France?"
    documents = [
        "Paris is the capital of France.",
        "The Eiffel Tower is located in Paris.",
        "Berlin is the capital of Germany.",
        "The capital of Italy is Rome.",
    ]

    print(f"Query: {query}\n")
    print("Ranked documents by cosine similarity:\n")

    ranked = await rank_documents_by_similarity(embeddings, query, documents)
    for similarity, doc in ranked:
        print(f"Similarity: {similarity:.4f} | Document: {doc}")


if __name__ == "__main__":
    asyncio.run(main())
