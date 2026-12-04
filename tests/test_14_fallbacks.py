"""Tests for fallback chains with multiple failure modes.

These tests verify that LangChain runnables can be configured with
fallback chains that handle various failure scenarios, including
network errors, invalid model names, and multiple sequential failures.
"""

# Test matrix
# | Test | Description |
# |------|-------------|
# | test_primary_failure_uses_fallback | Verifies a fallback is invoked when the primary runnable fails. |
# | test_fallback_chain_multiple_failures | Verifies that multiple fallbacks are tried in order. |
# | test_fallback_on_specific_exception | Verifies fallback only triggers for specified exception types. |
# | test_fallback_preserves_input | Verifies the fallback receives the same input as the primary. |
# | test_all_fallbacks_fail_raises_last_exception | Verifies the last exception propagates when all fallbacks fail. |
# | test_fallback_with_init_chat_model | Verifies a fallback to a real chat model after a simulated failure. |
# | test_fallback_chain_with_real_models | Verifies a fallback chain between two real chat models. |

import os

import pytest
from langchain.chat_models import init_chat_model
from langchain_core.runnables import RunnableLambda


def _make_failing_runnable(exception):
    """Create a runnable that always raises the given exception."""

    def _fail(_input):
        raise exception

    return RunnableLambda(_fail)


def test_primary_failure_uses_fallback():
    """A fallback is invoked when the primary runnable fails."""

    def _primary(_input):
        raise ConnectionError("simulated network error")

    def _fallback(_input):
        return "fallback response"

    chain = RunnableLambda(_primary).with_fallbacks([RunnableLambda(_fallback)])
    result = chain.invoke("hello")
    assert result == "fallback response"


def test_fallback_chain_multiple_failures():
    """Multiple fallbacks are tried in order until one succeeds."""

    def _primary(_input):
        raise ValueError("primary failure")

    def _fallback_one(_input):
        raise RuntimeError("first fallback failure")

    def _fallback_two(_input):
        return "second fallback response"

    chain = RunnableLambda(_primary).with_fallbacks(
        [
            RunnableLambda(_fallback_one),
            RunnableLambda(_fallback_two),
        ]
    )
    result = chain.invoke("hello")
    assert result == "second fallback response"


def test_fallback_on_specific_exception():
    """Fallback only triggers for the specified exception types."""

    def _primary(_input):
        raise KeyError("missing key")

    def _fallback(_input):
        return "fallback response"

    chain = RunnableLambda(_primary).with_fallbacks(
        [RunnableLambda(_fallback)], exceptions=(ValueError,)
    )
    with pytest.raises(KeyError):
        chain.invoke("hello")


def test_fallback_preserves_input():
    """The fallback receives the same input as the primary runnable."""

    received = {}

    def _primary(_input):
        raise ConnectionError("simulated failure")

    def _fallback(_input):
        received["input"] = _input
        return "processed"

    chain = RunnableLambda(_primary).with_fallbacks([RunnableLambda(_fallback)])
    chain.invoke({"query": "test"})
    assert received["input"] == {"query": "test"}


def test_all_fallbacks_fail_raises_last_exception():
    """The last exception propagates when all fallbacks fail."""

    def _primary(_input):
        raise ValueError("primary failure")

    def _fallback(_input):
        raise RuntimeError("fallback failure")

    chain = RunnableLambda(_primary).with_fallbacks([RunnableLambda(_fallback)])
    with pytest.raises(RuntimeError):
        chain.invoke("hello")


@pytest.mark.skipif(not os.getenv("OPENAI_API_KEY"), reason="OpenAI API key not set")
def test_fallback_with_init_chat_model():
    """A real chat model is used as a fallback after a simulated failure."""

    def _primary(_input):
        raise ConnectionError("simulated network error")

    fallback = init_chat_model(
        model="gpt-3.5-turbo", model_provider="openai", temperature=0
    )
    chain = RunnableLambda(_primary).with_fallbacks([fallback])
    result = chain.invoke("Say hello")
    assert result.content


@pytest.mark.skipif(not os.getenv("OPENAI_API_KEY"), reason="OpenAI API key not set")
def test_fallback_chain_with_real_models():
    """A fallback chain between two real chat models handles an invalid primary model."""

    primary = init_chat_model(
        model="invalid-model-name", model_provider="openai", temperature=0
    )
    fallback = init_chat_model(
        model="gpt-3.5-turbo", model_provider="openai", temperature=0
    )
    chain = primary.with_fallbacks([fallback])
    result = chain.invoke("Say hello")
    assert result.content


if __name__ == "__main__":
    # Small demo of a fallback chain
    def _primary(_input):
        raise ConnectionError("simulated network error")

    def _fallback(_input):
        return "fallback response"

    chain = RunnableLambda(_primary).with_fallbacks([RunnableLambda(_fallback)])
    print(chain.invoke("hello"))
