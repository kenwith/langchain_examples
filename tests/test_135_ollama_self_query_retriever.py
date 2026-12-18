"""Test for the Ollama self-query retriever example."""

import os
from unittest.mock import MagicMock, patch

import pytest

from examples.ollama_self_query_retriever import build_self_query_retriever


@pytest.fixture
def mock_llm():
    """Provide a mock language model."""
    return MagicMock()


@pytest.fixture
def mock_vector_store():
    """Provide a mock vector store."""
    return MagicMock()


def test_build_self_query_retriever(mock_llm, mock_vector_store):
    """Test that the self-query retriever is built correctly."""
    with patch("examples.ollama_self_query_retriever.OllamaEmbeddings") as mock_embeddings, \
         patch("examples.ollama_self_query_retriever.Chroma") as mock_chroma:
        mock_embeddings.return_value = MagicMock()
        mock_chroma.from_documents.return_value = mock_vector_store

        retriever = build_self_query_retriever(mock_llm)

        from langchain.retrievers.self_query.base import SelfQueryRetriever
        assert isinstance(retriever, SelfQueryRetriever)
        assert retriever.llm == mock_llm
        assert retriever.vectorstore == mock_vector_store


def test_main_block():
    """Test the main block of the example."""
    # This test ensures the example can be executed without errors.
    # We mock the LLM and vector store to avoid network calls.
    with patch("examples.ollama_self_query_retriever.init_chat_model") as mock_init, \
         patch("examples.ollama_self_query_retriever.OllamaEmbeddings") as mock_emb, \
         patch("examples.ollama_self_query_retriever.Chroma") as mock_chroma:
        mock_init.return_value = MagicMock()
        mock_emb.return_value = MagicMock()
        mock_chroma.from_documents.return_value = MagicMock()

        # Import and run the main block
        import examples.ollama_self_query_retriever as example
        example.main()


if __name__ == "__main__":
    pytest.main([__file__])
