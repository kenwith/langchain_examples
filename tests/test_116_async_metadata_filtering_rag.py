"""Tests for the async metadata-filtering RAG example.

| Test function | Description |
|---------------|-------------|
| test_build_chain_initializes_chat_model | Verifies that the chain builder uses init_chat_model. |
| test_ask_returns_answer_from_chain | Verifies that ask returns the chain's answer and forwards the metadata filter. |
"""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

from examples.async_metadata_filtering_rag import ask, build_chain


def test_build_chain_initializes_chat_model():
    """build_chain should call init_chat_model exactly once."""
    with patch("examples.async_metadata_filtering_rag.init_chat_model") as mock_init:
        mock_init.return_value = MagicMock()
        vectorstore = MagicMock()
        asyncio.run(build_chain(vectorstore))
        mock_init.assert_called_once()


def test_ask_returns_answer_from_chain():
    """ask should pass the question and metadata filter to the chain and return the answer."""
    chain = MagicMock()
    chain.ainvoke = AsyncMock(return_value={"answer": "Mocked answer"})

    result = asyncio.run(
        ask(chain, "What is the capital of France?", {"country": "France"})
    )

    assert result == "Mocked answer"
    chain.ainvoke.assert_awaited_once()
    args = chain.ainvoke.await_args.args[0]
    assert args["question"] == "What is the capital of France?"
    filter_value = args.get("filter", args.get("metadata_filter"))
    assert filter_value == {"country": "France"}


if __name__ == "__main__":
    test_build_chain_initializes_chat_model()
    test_ask_returns_answer_from_chain()
    print("All tests passed.")
