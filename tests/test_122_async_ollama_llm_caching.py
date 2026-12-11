"""
Tests for examples/122_async_ollama_llm_caching.py
"""

import asyncio
from unittest.mock import AsyncMock, patch

from langchain.chat_models import init_chat_model
from langchain.cache import InMemoryCache
from langchain_core.outputs import Generation, LLMResult


def test_async_cached_call_returns_same_result():
    """
    Verify that the same prompt yields identical results when cached,
    and the underlying model is invoked only once.
    """
    model = init_chat_model(model="test-model", model_provider="ollama")
    model.cache = InMemoryCache()

    mock_response = LLMResult(generations=[[Generation(text="Hello")]])

    with patch.object(model, "_agenerate", new=AsyncMock(return_value=mock_response)) as mock_agenerate:
        async def run():
            result1 = await model.ainvoke("hello")
            result2 = await model.ainvoke("hello")
            return result1, result2

        result1, result2 = asyncio.run(run())

    assert result1 == "Hello"
    assert result2 == "Hello"
    assert mock_agenerate.call_count == 1


def test_async_cached_call_different_prompts():
    """
    Verify that different prompts are not cached together and
    each triggers a separate model invocation.
    """
    model = init_chat_model(model="test-model", model_provider="ollama")
    model.cache = InMemoryCache()

    mock_response = LLMResult(generations=[[Generation(text="World")]])

    with patch.object(model, "_agenerate", new=AsyncMock(return_value=mock_response)) as mock_agenerate:
        async def run():
            result1 = await model.ainvoke("hello")
            result2 = await model.ainvoke("world")
            return result1, result2

        result1, result2 = asyncio.run(run())

    assert result1 == "World"
    assert result2 == "World"
    assert mock_agenerate.call_count == 2


if __name__ == "__main__":
    test_async_cached_call_returns_same_result()
    test_async_cached_call_different_prompts()
    print("All tests passed.")
