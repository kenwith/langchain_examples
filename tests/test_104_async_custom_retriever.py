"""Tests for async custom retriever and RAG chain response formatting."""

import asyncio
from typing import List

import pytest
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain.chat_models import init_chat_model
from unittest.mock import AsyncMock, MagicMock, patch


class MockAsyncRetriever(BaseRetriever):
    """A simple async retriever for testing."""

    async def _aget_relevant_documents(self, query: str) -> List[Document]:
        # This method is mocked in tests
        raise NotImplementedError


# --- Test: Async Retriever ---
@pytest.mark.asyncio
async def test_async_retriever_returns_documents():
    """Test that the async retriever returns mocked documents."""
    retriever = MockAsyncRetriever()
    expected_docs = [
        Document(page_content="First document", metadata={"source": "doc1"}),
        Document(page_content="Second document", metadata={"source": "doc2"}),
    ]
    # Mock the private method
    retriever._aget_relevant_documents = AsyncMock(return_value=expected_docs)

    docs = await retriever.ainvoke("test query")
    assert docs == expected_docs
    retriever._aget_relevant_documents.assert_awaited_once_with("test query")


@pytest.mark.asyncio
async def test_async_retriever_handles_empty_query():
    """Test that the async retriever handles an empty query."""
    retriever = MockAsyncRetriever()
    retriever._aget_relevant_documents = AsyncMock(return_value=[])

    docs = await retriever.ainvoke("")
    assert docs == []
    retriever._aget_relevant_documents.assert_awaited_once_with("")


# --- Test: RAG Chain Response Formatting ---
def test_rag_chain_formats_response_with_sources():
    """Test that the RAG chain formats the response with sources."""
    # Mock retriever
    retriever = MagicMock()
    docs = [
        Document(page_content="Context A", metadata={"source": "doc1"}),
        Document(page_content="Context B", metadata={"source": "doc2"}),
    ]
    retriever.ainvoke = AsyncMock(return_value=docs)

    # Mock chat model
    mock_chat = MagicMock()
    mock_chat.ainvoke = AsyncMock(return_value="Generated answer")

    # Build a simple RAG chain
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful assistant. Use the following context to answer."),
        ("human", "Context: {context}\n\nQuestion: {question}"),
    ])
    chain = (
        {
            "context": retriever,
            "question": lambda x: x["question"],
        }
        | prompt
        | mock_chat
        | StrOutputParser()
    )

    # Invoke the chain
    result = asyncio.run(chain.ainvoke({"question": "What is the answer?"}))

    # Verify the output
    assert result == "Generated answer"

    # Check that the retriever was called with the question
    retriever.ainvoke.assert_awaited_once_with("What is the answer?")

    # Check that the model received formatted context
    mock_chat.ainvoke.assert_awaited_once()
    prompt_args = mock_chat.ainvoke.call_args[0][0]
    assert "Context A" in prompt_args.to_string()
    assert "Context B" in prompt_args.to_string()


def test_rag_chain_formats_response_without_sources():
    """Test that the RAG chain handles empty context gracefully."""
    retriever = MagicMock()
    retriever.ainvoke = AsyncMock(return_value=[])

    mock_chat = MagicMock()
    mock_chat.ainvoke = AsyncMock(return_value="No context provided")

    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful assistant. Use the following context to answer."),
        ("human", "Context: {context}\n\nQuestion: {question}"),
    ])
    chain = (
        {
            "context": retriever,
            "question": lambda x: x["question"],
        }
        | prompt
        | mock_chat
        | StrOutputParser()
    )

    result = asyncio.run(chain.ainvoke({"question": "Hello?"}))

    assert result == "No context provided"
    retriever.ainvoke.assert_awaited_once_with("Hello?")
    mock_chat.ainvoke.assert_awaited_once()


# --- __main__ Demo ---
if __name__ == "__main__":
    # Simple demonstration of the async retriever and RAG chain
    async def demo():
        retriever = MockAsyncRetriever()
        retriever._aget_relevant_documents = AsyncMock(
            return_value=[Document(page_content="Demo context")]
        )
        docs = await retriever.ainvoke("demo query")
        print(f"Retrieved docs: {docs}")

        # Build a real chain with a mocked model (no API call)
        mock_chat = MagicMock()
        mock_chat.ainvoke = AsyncMock(return_value="Demo answer")
        prompt = ChatPromptTemplate.from_messages([
            ("system", "You are a helpful assistant."),
            ("human", "Context: {context}\n\nQuestion: {question}"),
        ])
        chain = (
            {
                "context": retriever,
                "question": lambda x: x["question"],
            }
            | prompt
            | mock_chat
            | StrOutputParser()
        )
        result = await chain.ainvoke({"question": "What is this?"})
        print(f"RAG answer: {result}")

    asyncio.run(demo())
