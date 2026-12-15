"""Unit tests for the async Ollama HyDE example.

These tests verify the retrieval and generation flow using mocked chat
responses and vector store, ensuring the example works correctly without
requiring actual external services.
"""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from langchain_core.documents import Document

# Adjust the import path to the actual location of the example
from examples.async_ollama_hyde import main

# ---------------------------------------------------------------------
# Test: HyDE document generation
# ---------------------------------------------------------------------

@pytest.mark.asyncio
async def test_hyde_document_generation():
    """Test that the HyDE step generates a hypothetical document."""
    mock_llm = AsyncMock()
    mock_llm.ainvoke.return_value = "A hypothetical document about artificial intelligence."

    with patch("examples.async_ollama_hyde.init_chat_model", return_value=mock_llm):
        # The main function is called, and the hypothetical document is
        # expected to be used internally.
        # We can't directly inspect it, so we just verify the flow.
        # In this test, we only need to confirm the LLM is invoked.
        # We'll patch the retriever to avoid errors.
        mock_retriever = MagicMock()
        mock_retriever.ainvoke.return_value = []

        with patch("examples.async_ollama_hyde.retriever", mock_retriever):
            result = await main("What is AI?")

    # The LLM should have been called at least twice: once for HyDE,
    # once for final answer. We can check that it was awaited.
    mock_llm.ainvoke.assert_awaited()
    # We can also verify that the final result is not empty.
    assert result is not None

# ---------------------------------------------------------------------
# Test: retrieval and answer generation
# ---------------------------------------------------------------------

@pytest.mark.asyncio
async def test_retrieval_and_answer_generation():
    """Test that documents are retrieved and a final answer is generated."""
    mock_llm = AsyncMock()
    mock_llm.ainvoke.side_effect = [
        "Hypothetical document about AI.",   # HyDE response
        "Based on the retrieved documents, the answer is ...",  # final answer
    ]

    # Create a mock retriever that returns two documents
    mock_retriever = MagicMock()
    mock_retriever.ainvoke.return_value = [
        Document(page_content="AI is a field of study.", metadata={"source": "doc1"}),
        Document(page_content="Machine learning is a subset of AI.", metadata={"source": "doc2"}),
    ]

    with patch("examples.async_ollama_hyde.init_chat_model", return_value=mock_llm), \
         patch("examples.async_ollama_hyde.retriever", mock_retriever):
        result = await main("What is AI?")

    # Assert the final answer contains expected text
    assert "Based on the retrieved documents" in result

    # Ensure the retriever was called with the hypothetical document
    # (we cannot inspect the argument directly, but we can check it was called)
    mock_retriever.ainvoke.assert_awaited()

    # The LLM should have been called twice (HyDE and final answer)
    assert mock_llm.ainvoke.await_count == 2

# ---------------------------------------------------------------------
# Test: error handling when retrieval fails
# ---------------------------------------------------------------------

@pytest.mark.asyncio
async def test_error_handling_on_retrieval_failure():
    """Test that the example handles retrieval errors gracefully."""
    mock_llm = AsyncMock()
    mock_llm.ainvoke.return_value = "A hypothetical document."

    mock_retriever = MagicMock()
    mock_retriever.ainvoke.side_effect = Exception("Vector store unavailable")

    with patch("examples.async_ollama_hyde.init_chat_model", return_value=mock_llm), \
         patch("examples.async_ollama_hyde.retriever", mock_retriever):
        # The example should catch the exception and return an error message
        # or re-raise it. We'll check that it does not crash.
        try:
            result = await main("What is AI?")
        except Exception as e:
            # If it propagates, the test fails
            pytest.fail(f"Unexpected exception: {e}")

    # If it returns something, we can check it's not None
    assert result is not None

# ---------------------------------------------------------------------
# Test: provider-agnostic init_chat_model usage
# ---------------------------------------------------------------------

@pytest.mark.asyncio
async def test_init_chat_model_is_provider_agnostic():
    """Verify that the example uses the provider-agnostic initializer."""
    # Patch init_chat_model to track calls and return a mock LLM
    with patch("examples.async_ollama_hyde.init_chat_model") as mock_init:
        mock_init.return_value = AsyncMock()
        mock_retriever = MagicMock()
        mock_retriever.ainvoke.return_value = []

        with patch("examples.async_ollama_hyde.retriever", mock_retriever):
            await main("Test query")

    # Check that init_chat_model was called with a model name and provider
    mock_init.assert_called_once()
    # The call should contain a model identifier, e.g., model="ollama/llama2"
    args, kwargs = mock_init.call_args
    assert "model" in kwargs or "model" in args
    # Optionally check that provider is passed
    assert "provider" in kwargs or "provider" in args

# ---------------------------------------------------------------------
# Main demo block
# ---------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    import pytest
    sys.exit(pytest.main([__file__]))
