"""Tests for the async Ollama reranking example.

These tests validate the behavior of the async Ollama reranking example
using mocked models so that no external API calls are made.
"""

import asyncio
from unittest.mock import AsyncMock, patch

from langchain_core.documents import Document

from examples.async_ollama_reranking import rerank_documents

# ---------------------------------------------------------------------------
# | Test ID | Description                                                  |
# |---------|--------------------------------------------------------------|
# | 138-1   | Verifies rerank_documents returns reranked documents.      |
# | 138-2   | Verifies init_chat_model is called with provider "ollama". |
# | 138-3   | Verifies rerank_documents handles an empty document list.  |
# ---------------------------------------------------------------------------


def test_rerank_documents_returns_reranked_documents():
    """Verify that rerank_documents returns the reranked documents."""
    async def _run():
        fake_model = AsyncMock()
        fake_model.ainvoke.return_value = "generated answer"

        fake_reranker = AsyncMock()
        fake_reranker.ainvoke.return_value = [
            Document(page_content="relevant doc"),
        ]

        with patch(
            "examples.async_ollama_reranking.init_chat_model",
            return_value=fake_model,
        ), patch(
            "examples.async_ollama_reranking.OllamaReranker",
            return_value=fake_reranker,
        ):
            result = await rerank_documents(
                "test query",
                [Document(page_content="original doc")],
            )

        return result

    result = asyncio.run(_run())

    assert isinstance(result, list)
    assert len(result) == 1
    assert result[0].page_content == "relevant doc"


def test_init_chat_model_called_with_ollama_provider():
    """Verify that init_chat_model is called with the ollama provider."""
    async def _run():
        fake_model = AsyncMock()
        fake_reranker = AsyncMock()
        fake_reranker.ainvoke.return_value = []

        with patch(
            "examples.async_ollama_reranking.init_chat_model",
            return_value=fake_model,
        ) as mock_init, patch(
            "examples.async_ollama_reranking.OllamaReranker",
            return_value=fake_reranker,
        ):
            await rerank_documents("query", [Document(page_content="doc")])

        return mock_init

    mock_init = asyncio.run(_run())

    mock_init.assert_called_once()
    call_args = mock_init.call_args
    provider = call_args.kwargs.get("provider") or call_args.args[0]
    assert provider == "ollama"
    assert "model" in call_args.kwargs


def test_rerank_documents_handles_empty_document_list():
    """Verify that rerank_documents handles an empty document list."""
    async def _run():
        fake_model = AsyncMock()
        fake_reranker = AsyncMock()
        fake_reranker.ainvoke.return_value = []

        with patch(
            "examples.async_ollama_reranking.init_chat_model",
            return_value=fake_model,
        ), patch(
            "examples.async_ollama_reranking.OllamaReranker",
            return_value=fake_reranker,
        ):
            result = await rerank_documents("query", [])

        return result

    result = asyncio.run(_run())

    assert result == []


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__]))
