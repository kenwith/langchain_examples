"""Tests for examples/121_ollama_llm_caching.py.

These tests verify that the LLM cache is used and that repeated calls return
the same content, using mocked Ollama responses.

| Test | Description |
|------|-------------|
| test_ollama_llm_caching_uses_cache | Verifies the cache is used for repeated calls. |
| test_ollama_llm_caching_repeated_calls_return_same_content | Verifies repeated calls return the same content. |
"""

from unittest.mock import patch

import pytest
from langchain.cache import InMemoryCache
from langchain.chat_models import init_chat_model
from langchain.globals import set_llm_cache
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult


class FakeChatModel(BaseChatModel):
    """A fake chat model that records the number of _generate calls."""

    calls: int = 0

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.calls += 1
        return ChatResult(
            generations=[ChatGeneration(message=AIMessage(content=f"Response {self.calls}"))]
        )

    @property
    def _llm_type(self) -> str:
        return "fake"


@pytest.fixture(autouse=True)
def clear_cache():
    """Clear the LLM cache before and after each test."""
    set_llm_cache(None)
    yield
    set_llm_cache(None)


def test_ollama_llm_caching_uses_cache():
    """Verify that the cache prevents a second call to the underlying model."""
    set_llm_cache(InMemoryCache())
    fake_model = FakeChatModel()

    with patch("langchain.chat_models.init_chat_model", return_value=fake_model):
        llm = init_chat_model("llama3", model_provider="ollama")
        llm.invoke("Hello")
        llm.invoke("Hello")

    assert fake_model.calls == 1


def test_ollama_llm_caching_repeated_calls_return_same_content():
    """Verify that repeated calls return the same cached content."""
    set_llm_cache(InMemoryCache())
    fake_model = FakeChatModel()

    with patch("langchain.chat_models.init_chat_model", return_value=fake_model):
        llm = init_chat_model("llama3", model_provider="ollama")
        first = llm.invoke("Hello")
        second = llm.invoke("Hello")

    assert first.content == second.content == "Response 1"


if __name__ == "__main__":
    set_llm_cache(InMemoryCache())
    fake_model = FakeChatModel()

    with patch("langchain.chat_models.init_chat_model", return_value=fake_model):
        llm = init_chat_model("llama3", model_provider="ollama")
        first = llm.invoke("Hello")
        second = llm.invoke("Hello")

    print(first.content)
    print(second.content)
    print(f"Underlying calls: {fake_model.calls}")
