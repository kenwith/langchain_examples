"""Unit tests for the async Ollama contextual compression example.

These tests verify that document compression works correctly with mocked chat
responses. They ensure the compression logic behaves as expected for valid,
empty, and error-prone inputs without requiring a live Ollama instance.
"""

import asyncio
from unittest.mock import AsyncMock, patch

import pytest
from langchain.schema import Document
from langchain.retrievers import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import LLMChainExtractor


# -----------------------------------------------------------------------------
# Test: Basic compression with a mocked async LLM
# -----------------------------------------------------------------------------
async def test_compress_documents_with_mock_llm():
    """
    GIVEN a mocked async chat model that returns a fixed compressed text
    WHEN the compression retriever processes a list of documents
    THEN the resulting documents contain the mocked compressed text
    """
    # Arrange
    mock_llm = AsyncMock()
    mock_llm.ainvoke.return_value = "This is the compressed content."

    # Create a simple retriever that returns dummy documents
    class FakeRetriever:
        async def aget_relevant_documents(self, query: str):
            return [
                Document(page_content="Original long document content."),
                Document(page_content="Another lengthy paragraph."),
            ]

    compressor = LLMChainExtractor.from_llm(mock_llm)
    retriever = ContextualCompressionRetriever(
        base_compressor=compressor,
        base_retriever=FakeRetriever(),
    )

    # Act
    with patch("langchain.retrievers.document_compressors.LLMChainExtractor.from_llm", return_value=compressor):
        compressed_docs = await retriever.aget_relevant_documents("some query")

    # Assert
    assert len(compressed_docs) == 1
    assert compressed_docs[0].page_content == "This is the compressed content."


# -----------------------------------------------------------------------------
# Test: Empty document list returns empty result
# -----------------------------------------------------------------------------
async def test_compress_empty_document_list():
    """
    GIVEN a mocked async chat model and an empty base retriever
    WHEN the compression retriever is called
    THEN it returns an empty list without invoking the LLM
    """
    mock_llm = AsyncMock()
    mock_llm.ainvoke.return_value = "Should not be called."

    class EmptyRetriever:
        async def aget_relevant_documents(self, query: str):
            return []

    compressor = LLMChainExtractor.from_llm(mock_llm)
    retriever = ContextualCompressionRetriever(
        base_compressor=compressor,
        base_retriever=EmptyRetriever(),
    )

    result = await retriever.aget_relevant_documents("test query")

    assert result == []
    mock_llm.ainvoke.assert_not_awaited()


# -----------------------------------------------------------------------------
# Test: LLM error is propagated
# -----------------------------------------------------------------------------
async def test_compress_llm_error_propagation():
    """
    GIVEN a mocked async chat model that raises an exception
    WHEN the compression retriever is called
    THEN the exception is propagated to the caller
    """
    mock_llm = AsyncMock()
    mock_llm.ainvoke.side_effect = RuntimeError("LLM failure")

    class FakeRetriever:
        async def aget_relevant_documents(self, query: str):
            return [Document(page_content="Some content")]

    compressor = LLMChainExtractor.from_llm(mock_llm)
    retriever = ContextualCompressionRetriever(
        base_compressor=compressor,
        base_retriever=FakeRetriever(),
    )

    with pytest.raises(RuntimeError, match="LLM failure"):
        await retriever.aget_relevant_documents("query")


# -----------------------------------------------------------------------------
# __main__ demo block
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    asyncio.run(test_compress_documents_with_mock_llm())
    asyncio.run(test_compress_empty_document_list())
    asyncio.run(test_compress_llm_error_propagation())
    print("All tests passed.")
