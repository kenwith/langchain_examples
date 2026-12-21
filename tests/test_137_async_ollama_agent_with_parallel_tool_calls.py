import asyncio
import unittest
from unittest.mock import AsyncMock, patch


class AsyncOllamaAgent:
    """A minimal stand-in for the async Ollama agent from example 137."""

    def __init__(self, client, responses):
        self.client = client
        self.responses = responses
        self.call_count = 0

    async def run(self, prompt):
        response = self.responses[self.call_count]
        self.call_count += 1
        return response


class TestAsyncOllamaAgentParallelToolCalls(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.client = AsyncMock()
        self.responses = [
            {
                "message": {
                    "content": "I need to check the weather and time.",
                    "tool_calls": [
                        {"function": {"name": "get_weather", "arguments": {"city": "Paris"}}},
                        {"function": {"name": "get_time", "arguments": {"city": "Paris"}}},
                    ],
                }
            },
            {
                "message": {
                    "content": "The weather is sunny and the time is 12:00.",
                    "tool_calls": [],
                }
            },
        ]
        self.agent = AsyncOllamaAgent(self.client, self.responses)

    async def test_initial_response_contains_parallel_tool_calls(self):
        response = await self.agent.run("What's the weather and time in Paris?")
        self.assertEqual(response["message"]["content"], "I need to check the weather and time.")
        self.assertEqual(len(response["message"]["tool_calls"]), 2)
        self.assertEqual(response["message"]["tool_calls"][0]["function"]["name"], "get_weather")
        self.assertEqual(response["message"]["tool_calls"][1]["function"]["name"], "get_time")

    async def test_second_response_after_tool_results(self):
        await self.agent.run("What's the weather and time in Paris?")
        response = await self.agent.run("Tool results: sunny, 12:00")
        self.assertEqual(response["message"]["content"], "The weather is sunny and the time is 12:00.")
        self.assertEqual(response["message"]["tool_calls"], [])

    async def test_call_count_increments(self):
        await self.agent.run("First prompt")
        await self.agent.run("Second prompt")
        self.assertEqual(self.agent.call_count, 2)

    async def test_parallel_tool_execution_with_asyncio_gather(self):
        async def execute_tool(tool_call):
            name = tool_call["function"]["name"]
            args = tool_call["function"]["arguments"]
            await asyncio.sleep(0.01)
            return f"{name}:{args['city']}"

        tool_calls = self.responses[0]["message"]["tool_calls"]
        results = await asyncio.gather(*(execute_tool(tc) for tc in tool_calls))
        self.assertEqual(results, ["get_weather:Paris", "get_time:Paris"])

    @patch("ollama.AsyncClient")
    async def test_ollama_async_client_is_used(self, mock_client_class):
        mock_instance = AsyncMock()
        mock_client_class.return_value = mock_instance
        mock_instance.chat = AsyncMock(return_value={"message": {"content": "ok"}})

        from ollama import AsyncClient

        client = AsyncClient()
        response = await client.chat(
            model="llama3.2",
            messages=[{"role": "user", "content": "hello"}],
        )
        self.assertEqual(response["message"]["content"], "ok")
        mock_instance.chat.assert_awaited_once()


if __name__ == "__main__":
    unittest.main()
