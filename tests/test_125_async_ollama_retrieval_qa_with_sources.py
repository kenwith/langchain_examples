"""Unit tests for example 125: Async Ollama Retrieval QA with Sources.

These tests verify the source formatting logic and the retrieval QA
pipeline using mocked components to isolate the behaviour of the example.
The tests are provider-agnostic and do not require real API credentials.
"""

import os
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from langchain_core.documents import Document

# Import the example module (adjust the import path as needed)
from examples.async_ollama_retrieval_qa_with_sources import (
    format_sources,
    run_retrieval_qa,
)


# -----------------------------------------------------------------------------
# Test: source formatting
# -----------------------------------------------------------------------------
def test_format_sources_returns_expected_string():
    """Format a list of documents with metadata into a readable source block."""
    documents = [
        Document(
            page_content="Content A",
            metadata={"source": "doc1.pdf", "page": 1},
        ),
        Document(
            page_content="Content B",
            metadata={"source": "doc2.txt", "page": None},
        ),
    ]

    formatted = format_sources(documents)

    # The output should contain both sources and page numbers where available
    assert "doc1.pdf" in formatted
    assert "page 1" in formatted
    assert "doc2.txt" in formatted
    # Page None should be omitted or handled gracefully
    assert "page None" not in formatted


def test_format_sources_handles_empty_list():
    """An empty list of documents should produce an empty source string."""
    assert format_sources([]) == ""


def test_format_sources_handles_missing_metadata():
    """Documents without metadata should not raise an error."""
    documents = [Document(page_content="Just content")]
    formatted = format_sources(documents)
    # Should still return something, but not crash
    assert isinstance(formatted, str)


# -----------------------------------------------------------------------------
# Test: mocked retrieval QA with sources
# -----------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_run_retrieval_qa_with_mocked_retriever_and_llm():
    """Run the retrieval QA chain with mocked retriever and LLM.

    The retriever returns a fixed set of documents, and the LLM is mocked
    to return a known answer. The final output should include the answer
    and the formatted sources.
    """
    # Mock the retriever to return two documents
    mock_retriever = AsyncMock()
    mock_retriever.ainvoke.return_value = [
        Document(
            page_content="Relevant info",
            metadata={"source": "source1.pdf", "page": 3},
        ),
        Document(
            page_content="More info",
            metadata={"source": "source2.txt", "page": 7},
        ),
    ]

    # Mock the LLM to return a simple answer
    mock_llm = AsyncMock()
    mock_llm.ainvoke.return_value = "This is the generated answer."

    # Patch the chat model initialisation to return the mock LLM
    with patch(
        "examples.async_ollama_retrieval_qa_with_sources.init_chat_model",
        return_value=mock_llm,
    ):
        # Patch the retriever creation (assume it is built inside the function)
        with patch(
            "examples.async_ollama_retrieval_qa_with_sources.create_retriever",
            return_value=mock_retriever,
        ):
            result = await run_retrieval_qa(
                query="What is the answer?",
                # Any other parameters the function expects can be added here
            )

    # The result should contain the answer and the sources
    assert "This is the generated answer." in result
    assert "source1.pdf" in result
    assert "source2.txt" in result


@pytest.mark.asyncio
async def test_run_retrieval_qa_handles_no_documents():
    """If the retriever returns no documents, the function should still work."""
    mock_retriever = AsyncMock()
    mock_retriever.ainvoke.return_value = []

    mock_llm = AsyncMock()
    mock_llm.ainvoke.return_value = "No sources found."

    with patch(
        "examples.async_ollama_retrieval_qa_with_sources.init_chat_model",
        return_value=mock_llm,
    ):
        with patch(
            "examples.async_ollama_retrieval_qa_with_sources.create_retriever",
            return_value=mock_retriever,
        ):
            result = await run_retrieval_qa(query="Anything")

    assert "No sources found." in result
    # The source section should be empty or indicate no sources
    assert "Sources:" not in result or "No sources" in result


# -----------------------------------------------------------------------------
# Demo / manual run
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    pytest.main([__file__])
