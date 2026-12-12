"""Unit tests for the async Ollama agent example with tools and memory."""

import unittest
from unittest.mock import AsyncMock, patch

from examples.async_ollama_agent_with_tools_and_memory import (
    AsyncOllamaAgentWithToolsAndMemory,
    TOOLS,
)


class TestAsyncOllamaAgentWithToolsAndMemory(unittest.IsolatedAsyncioTestCase):
    """Test suite for AsyncOllamaAgentWithToolsAndMemory."""

    async def asyncSetUp(self):
        """Create a fresh agent for each test."""
        self.agent = AsyncOllamaAgentWithToolsAndMemory()
        self.agent.memory = []
        self.agent.tools = {
            "get_weather": AsyncMock(return_value="sunny"),
            "calculator": AsyncMock(return_value="42"),
        }

    async def test_tool_invocation(self):
        """Agent should invoke the requested tool and return the final response."""
        ollama_responses = [
            '{"tool": "get_weather", "arguments": {"location": "Paris"}}',
            "The weather in Paris is sunny.",
        ]
        with patch.object(self.agent, "_call_ollama", side_effect=ollama_responses) as mock_call:
            response = await self.agent.chat("What's the weather in Paris?")

        self.assertEqual(response, "The weather in Paris is sunny.")
        self.agent.tools["get_weather"].assert_awaited_once_with(location="Paris")
        self.assertEqual(mock_call.await_count, 2)

    async def test_memory_retention(self):
        """Agent should keep conversation history between turns."""
        with patch.object(self.agent, "_call_ollama", return_value="Hello, human!") as mock_call:
            await self.agent.chat("Hi")
            await self.agent.chat("Remember this?")

        self.assertEqual(len(self.agent.memory), 4)
        self.assertEqual(self.agent.memory[0]["role"], "user")
        self.assertEqual(self.agent.memory[0]["content"], "Hi")
        self.assertEqual(self.agent.memory[1]["role"], "assistant")
        self.assertEqual(self.agent.memory[1]["content"], "Hello, human!")
        self.assertEqual(self.agent.memory[2]["role"], "user")
        self.assertEqual(self.agent.memory[2]["content"], "Remember this?")
        self.assertEqual(mock_call.await_count, 2)

    async def test_tool_definition_list_is_not_empty(self):
        """The example should define at least one tool."""
        self.assertTrue(TOOLS)


if __name__ == "__main__":
    unittest.main()
