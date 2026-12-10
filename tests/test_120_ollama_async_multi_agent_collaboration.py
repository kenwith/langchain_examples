"""Tests for the Ollama async multi-agent collaboration example.

This test module verifies that the multi-agent collaboration example runs
end to end when Ollama responses are mocked. The example uses the
provider-agnostic ``init_chat_model`` function to create chat models for
multiple agents and executes them concurrently with ``asyncio``.
"""

import asyncio
import sys
from unittest.mock import patch

import pytest
from langchain_core.messages import AIMessage

try:
    from examples.ollama_async_multi_agent_collaboration import main
except ImportError:
    from ollama_async_multi_agent_collaboration import main


class FakeOllamaModel:
    """A fake chat model that returns canned responses based on the task."""

    async def ainvoke(self, messages, **kwargs):
        human_content = ""
        for message in messages:
            if message.type == "human":
                human_content = message.content
                break
        task = human_content.lower()
        if "write" in task:
            return AIMessage(content="A robot named Bolt explored the city.")
        if "review" in task:
            return AIMessage(content="The story is engaging but could use more dialogue.")
        if "summar" in task:
            return AIMessage(content="Bolt the robot explores the city.")
        return AIMessage(content="Default response.")


# ---------------------------------------------------------------------------
# Test 120: Ollama Async Multi-Agent Collaboration
# ---------------------------------------------------------------------------
def test_ollama_async_multi_agent_collaboration():
    """Run the multi-agent collaboration example with mocked Ollama responses."""
    module = sys.modules[main.__module__]
    with patch.object(module, "init_chat_model", return_value=FakeOllamaModel()), \
         patch("asyncio.sleep", return_value=None):
        results = asyncio.run(main())

    assert results is not None
    assert "Bolt" in str(results)


if __name__ == "__main__":
    pytest.main([__file__])
