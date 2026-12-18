"""Test coverage for the async Ollama metadata filtering RAG example.

| Test | Description |
|------|-------------|
| test_async_ollama_metadata_filtering_rag_with_mocked_retrieval_and_model | Verifies the RAG chain returns an answer using mocked retrieval and model calls. |
"""

import asyncio
from unittest.mock import AsyncMock, patch

import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage


@pytest.mark.asyncio
async def test_async_ollama_metadata_filtering_rag_with_mocked_retrieval_and_model(capsys):
    """Verify the async Ollama metadata filtering RAG example with mocked retrieval and model calls."""
    # Mock documents returned by the retriever
    docs = [
        Document(
            page_content="LangChain is a framework for building LLM applications.",
            metadata={"source": "guide"},
        ),
        Document(
            page_content="Ollama enables local model execution.",
            metadata={"source": "guide"},
        ),
    ]

    # Mock retriever
    mock_retriever = AsyncMock()
    mock_retriever.ainvoke.return_value = docs

    # Mock chat model
    mock_model = AsyncMock()
    mock_model.ainvoke.return_value = AIMessage(
        content="LangChain is a framework and Ollama runs locally."
    )

    # Patch the example's dependencies
    with patch(
        "examples.async_ollama_metadata_filtering_rag.init_chat_model",
        return_value=mock_model,
    ), patch(
        "examples.async_ollama_metadata_filtering_rag.build_retriever",
        return_value=mock_retriever,
    ):
        from examples.async_ollama_metadata_filtering_rag import main

        await main()

        captured = capsys.readouterr()
        assert "LangChain" in captured.out
        assert "Ollama" in captured.out
        mock_retriever.ainvoke.assert_awaited_once()


if __name__ == "__main__":
    asyncio.run(test_async_ollama_metadata_filtering_rag_with_mocked_retrieval_and_model())
    print("Test passed.")
