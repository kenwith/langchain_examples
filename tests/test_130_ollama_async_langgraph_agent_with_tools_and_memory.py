"""Tests for the async Ollama LangGraph agent with tools and memory example.

| Test | Description |
|------|-------------|
| test_agent_returns_response_with_mocked_llm | Verifies a basic response is returned. |
| test_agent_uses_tools_when_needed | Verifies that a tool is called and its result is used. |
| test_agent_memory_persists_across_turns | Verifies that conversation history is retained. |
| test_agent_handles_multiple_tool_calls | Verifies that multiple tool calls are executed. |

These tests use mocked LLM responses and mocked tool functions. They do not
require a live Ollama instance or any real credentials. The model is obtained
through ``init_chat_model``, which keeps the tests provider-agnostic.
"""

import asyncio
from unittest.mock import AsyncMock, patch

from langchain_core.messages import AIMessage, HumanMessage

from examples.ollama_async_langgraph_agent_with_tools_and_memory import (
    create_agent,
    run_agent,
)

MODULE_PATH = "examples.ollama_async_langgraph_agent_with_tools_and_memory"


class FakeChatModel:
    """A minimal async chat model that returns scripted responses."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def bind_tools(self, tools, **kwargs):
        """Return the same model instance, as required by LangGraph."""
        return self

    async def ainvoke(self, messages, **kwargs):
        """Record the messages and return the next scripted response."""
        self.calls.append(messages)
        if not self.responses:
            return AIMessage(content="No more scripted responses.")
        return self.responses.pop(0)


def run_async(coro):
    """Run a coroutine synchronously and return its result."""
    return asyncio.run(coro)


def make_scripted_model(responses):
    """Create a FakeChatModel with the given list of AIMessage responses."""
    return FakeChatModel(responses)


def get_test_config():
    """Return a config dict with a unique thread id for memory testing."""
    return {"configurable": {"thread_id": "test-thread-130"}}


def test_agent_returns_response_with_mocked_llm():
    """Test: agent returns a response when the LLM is mocked.

    Verifies that a simple user message produces an assistant response
    when the model is replaced by a fake with a scripted answer.
    """
    fake_model = make_scripted_model([AIMessage(content="Hello from mocked model")])

    with patch(f"{MODULE_PATH}.init_chat_model", return_value=fake_model), patch(
        f"{MODULE_PATH}.get_current_time", new=AsyncMock(return_value="12:00")
    ), patch(f"{MODULE_PATH}.search_web", new=AsyncMock(return_value="Mocked web result")):
        agent = create_agent()
        result = run_async(
            run_agent(
                agent,
                [HumanMessage(content="Hi there")],
                get_test_config(),
            )
        )

    assert "Hello from mocked model" in result["messages"][-1].content


def test_agent_uses_tools_when_needed():
    """Test: agent invokes a tool and uses the result.

    The fake model first returns a tool call, then returns a final answer
    that incorporates the tool output.
    """
    tool_call = {
        "name": "get_current_time",
        "args": {},
        "id": "call_1",
        "type": "tool_call",
    }
    fake_model = make_scripted_model(
        [
            AIMessage(content="", tool_calls=[tool_call]),
            AIMessage(content="The time is 12:00"),
        ]
    )

    mock_time_tool = AsyncMock(return_value="12:00")

    with patch(f"{MODULE_PATH}.init_chat_model", return_value=fake_model), patch(
        f"{MODULE_PATH}.get_current_time", new=mock_time_tool
    ), patch(f"{MODULE_PATH}.search_web", new=AsyncMock(return_value="Mocked web result")):
        agent = create_agent()
        result = run_async(
            run_agent(
                agent,
                [HumanMessage(content="What time is it?")],
                get_test_config(),
            )
        )

    mock_time_tool.assert_awaited_once()
    assert "The time is 12:00" in result["messages"][-1].content


def test_agent_memory_persists_across_turns():
    """Test: agent retains conversation history.

    Two consecutive invocations with the same thread id should show the
    first user message in the message history of the second invocation.
    """
    fake_model = make_scripted_model(
        [
            AIMessage(content="First response"),
            AIMessage(content="Second response"),
        ]
    )

    with patch(f"{MODULE_PATH}.init_chat_model", return_value=fake_model), patch(
        f"{MODULE_PATH}.get_current_time", new=AsyncMock(return_value="12:00")
    ), patch(f"{MODULE_PATH}.search_web", new=AsyncMock(return_value="Mocked web result")):
        agent = create_agent()
        config = get_test_config()

        run_async(
            run_agent(
                agent,
                [HumanMessage(content="Remember this message")],
                config,
            )
        )
        run_async(
            run_agent(
                agent,
                [HumanMessage(content="Do you remember?")],
                config,
            )
        )

    # The second model call should include the first user message.
    second_call_messages = fake_model.calls[1]
    assert any(
        isinstance(message, HumanMessage) and "Remember this message" in message.content
        for message in second_call_messages
    )


def test_agent_handles_multiple_tool_calls():
    """Test: agent executes multiple tools in a single turn.

    The fake model returns two tool calls at once, and the agent should
    invoke both tools before producing a final answer.
    """
    first_tool_call = {
        "name": "get_current_time",
        "args": {},
        "id": "call_1",
        "type": "tool_call",
    }
    second_tool_call = {
        "name": "search_web",
        "args": {"query": "LangChain"},
        "id": "call_2",
        "type": "tool_call",
    }
    fake_model = make_scripted_model(
        [
            AIMessage(content="", tool_calls=[first_tool_call, second_tool_call]),
            AIMessage(content="Final answer with tool results"),
        ]
    )

    mock_time_tool = AsyncMock(return_value="12:00")
    mock_search_tool = AsyncMock(return_value="Mocked search result")

    with patch(f"{MODULE_PATH}.init_chat_model", return_value=fake_model), patch(
        f"{MODULE_PATH}.get_current_time", new=mock_time_tool
    ), patch(f"{MODULE_PATH}.search_web", new=mock_search_tool):
        agent = create_agent()
        result = run_async(
            run_agent(
                agent,
                [HumanMessage(content="Get the time and search for LangChain")],
                get_test_config(),
            )
        )

    mock_time_tool.assert_awaited_once()
    mock_search_tool.assert_awaited_once()
    assert "Final answer with tool results" in result["messages"][-1].content


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__]))
