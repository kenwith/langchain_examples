"""
Test module for the async multi-query retrieval example.
Uses mocks to avoid external API calls.
"""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# Assume the example module is at examples.async_multi_query_retrieval
# Adjust import path if necessary
from examples.async_multi_query_retrieval import (
    async_multi_query_retrieval,
    generate_queries,
    retrieve_documents,
)


@pytest.mark.asyncio
async def test_async_multi_query_retrieval_success():
    """Test that the async multi-query retrieval returns combined results."""
    # Mock the query generation
    mock_queries = ["query1", "query2"]
    mock_llm = AsyncMock()
    mock_llm.ainvoke.return_value = mock_queries

    # Mock the vector store retrieval
    mock_vectorstore = MagicMock()
    mock_vectorstore.asimilarity_search = AsyncMock(
        side_effect=[
            [MagicMock(page_content="doc1")],
            [MagicMock(page_content="doc2")],
        ]
    )

    # Patch the external calls
    with patch("examples.async_multi_query_retrieval.init_chat_model", return_value=mock_llm):
        with patch("examples.async_multi_query_retrieval.get_vectorstore", return_value=mock_vectorstore):
            result = await async_multi_query_retrieval("user query")

    # Verify the result contains both documents
    assert len(result) == 2
    assert result[0].page_content == "doc1"
    assert result[1].page_content == "doc2"


@pytest.mark.asyncio
async def test_async_multi_query_retrieval_no_queries():
    """Test behavior when no queries are generated."""
    mock_llm = AsyncMock()
    mock_llm.ainvoke.return_value = []

    mock_vectorstore = MagicMock()
    mock_vectorstore.asimilarity_search = AsyncMock()

    with patch("examples.async_multi_query_retrieval.init_chat_model", return_value=mock_llm):
        with patch("examples.async_multi_query_retrieval.get_vectorstore", return_value=mock_vectorstore):
            result = await async_multi_query_retrieval("user query")

    assert result == []
    mock_vectorstore.asimilarity_search.assert_not_awaited()


@pytest.mark.asyncio
async def test_generate_queries_uses_init_chat_model():
    """Test that generate_queries uses the provider-agnostic init_chat_model."""
    mock_llm = AsyncMock()
    mock_llm.ainvoke.return_value = ["q1", "q2"]

    with patch("examples.async_multi_query_retrieval.init_chat_model", return_value=mock_llm) as mock_init:
        queries = await generate_queries("original query")

    assert queries == ["q1", "q2"]
    mock_init.assert_called_once()


@pytest.mark.asyncio
async def test_retrieve_documents_uses_asimilarity_search():
    """Test that retrieve_documents calls asimilarity_search for each query."""
    mock_vectorstore = MagicMock()
    mock_vectorstore.asimilarity_search = AsyncMock(return_value=[MagicMock(page_content="doc")])

    docs = await retrieve_documents(mock_vectorstore, ["q1", "q2"])

    assert len(docs) == 2
    mock_vectorstore.asimilarity_search.assert_awaited_with("q1")
    mock_vectorstore.asimilarity_search.assert_awaited_with("q2")


def test_async_multi_query_retrieval_demo():
    """Run a simple demo in the __main__ block."""
    async def _demo():
        # Mock the retrieval for demonstration
        mock_llm = AsyncMock()
        mock_llm.ainvoke.return_value = ["What is X?", "Explain X"]
        mock_vectorstore = MagicMock()
        mock_vectorstore.asimilarity_search = AsyncMock(
            return_value=[MagicMock(page_content="Content about X")]
        )

        with patch("examples.async_multi_query_retrieval.init_chat_model", return_value=mock_llm):
            with patch("examples.async_multi_query_retrieval.get_vectorstore", return_value=mock_vectorstore):
                result = await async_multi_query_retrieval("Tell me about X")
                print("Retrieved documents:", [doc.page_content for doc in result])

    asyncio.run(_demo())


if __name__ == "__main__":
    # Run the demo
    test_async_multi_query_retrieval_demo()
