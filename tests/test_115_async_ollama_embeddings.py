"""Unit tests for async Ollama embeddings similarity scoring."""

import asyncio
from unittest.mock import AsyncMock, patch

import numpy as np
import pytest
from langchain_ollama import OllamaEmbeddings


def cosine_similarity(vec1: list[float], vec2: list[float]) -> float:
    """Compute cosine similarity between two vectors."""
    arr1 = np.array(vec1)
    arr2 = np.array(vec2)
    return float(np.dot(arr1, arr2) / (np.linalg.norm(arr1) * np.linalg.norm(arr2)))


def test_async_ollama_embeddings_similarity() -> None:
    """Verify similarity scores are computed correctly using mocked embeddings."""
    mock_vectors = [[1.0, 0.0], [0.0, 1.0], [0.7071, 0.7071]]
    texts = ["cat", "dog", "fish"]

    with patch.object(
        OllamaEmbeddings,
        "aembed_documents",
        new=AsyncMock(return_value=mock_vectors),
    ) as mock_aembed:
        embeddings = OllamaEmbeddings(model="test-model")
        vectors = asyncio.run(embeddings.aembed_documents(texts))

    # Verify the mock was called with the correct texts
    mock_aembed.assert_called_once_with(texts)

    # Compute similarity scores
    sim_01 = cosine_similarity(vectors[0], vectors[1])
    sim_02 = cosine_similarity(vectors[0], vectors[2])
    sim_12 = cosine_similarity(vectors[1], vectors[2])

    assert sim_01 == 0.0
    assert sim_02 == pytest.approx(0.7071, rel=1e-3)
    assert sim_12 == pytest.approx(0.7071, rel=1e-3)


def test_async_ollama_embeddings_empty_input() -> None:
    """Verify that an empty input list returns an empty list."""
    with patch.object(
        OllamaEmbeddings,
        "aembed_documents",
        new=AsyncMock(return_value=[]),
    ) as mock_aembed:
        embeddings = OllamaEmbeddings(model="test-model")
        vectors = asyncio.run(embeddings.aembed_documents([]))

    mock_aembed.assert_called_once_with([])
    assert vectors == []


if __name__ == "__main__":
    # Demonstrate provider-agnostic init_chat_model usage and Ollama embeddings
    from langchain.chat_models import init_chat_model

    # Initialize a chat model via init_chat_model (provider-agnostic)
    chat_model = init_chat_model("ollama", model="llama3")
    print("Chat model initialized:", chat_model)

    # Initialize Ollama embeddings directly
    embeddings_model = OllamaEmbeddings(model="nomic-embed-text")
    print("Embeddings model:", embeddings_model)

    # Run the tests
    test_async_ollama_embeddings_similarity()
    test_async_ollama_embeddings_empty_input()
    print("All tests passed.")
