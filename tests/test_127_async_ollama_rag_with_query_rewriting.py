"""Tests for the async Ollama RAG with query rewriting example."""

import asyncio
import importlib.util
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

# | Test # | Description |
# |--------|-------------|
# | 127    | Verify query rewriting and RAG chain are invoked |


def load_example_module():
    """Load the example module from the repository root."""
    repo_root = Path(__file__).resolve().parent.parent
    example_path = repo_root / "127_async_ollama_rag_with_query_rewriting.py"
    spec = importlib.util.spec_from_file_location("example_127", example_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_query_rewriting_and_rag_chain_invoked():
    """Mock the LLM and retriever to verify both steps are called."""
    example = load_example_module()

    # Mock the chat model with async responses for rewriting and generation.
    mock_llm = MagicMock()
    mock_llm.ainvoke = AsyncMock(side_effect=[
        "rewritten query",
        "generated answer",
    ])

    # Mock the retriever to return a single document.
    mock_retriever = MagicMock()
    mock_retriever.ainvoke = AsyncMock(return_value=[
        MagicMock(page_content="Relevant content")
    ])

    # Mock the vector store so from_documents().as_retriever() returns the mock.
    mock_vectorstore = MagicMock()
    mock_vectorstore.from_documents.return_value.as_retriever.return_value = mock_retriever

    with patch.object(example, "init_chat_model", return_value=mock_llm), \
         patch.object(example, "OllamaEmbeddings", return_value=MagicMock()), \
         patch.object(example, "DocArrayInMemorySearch", mock_vectorstore):
        # Run the example's async main function.
        asyncio.run(example.main())

    # The LLM should be called once for query rewriting and once for RAG generation.
    assert mock_llm.ainvoke.await_count == 2

    # The retriever should be called once to fetch context for the RAG chain.
    mock_retriever.ainvoke.assert_awaited_once()


if __name__ == "__main__":
    test_query_rewriting_and_rag_chain_invoked()
    print("Test passed.")
