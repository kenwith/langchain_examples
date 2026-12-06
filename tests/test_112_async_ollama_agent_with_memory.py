"""
Test for the async Ollama agent with memory example.

| Test | Description |
|------|-------------|
| test_agent_response_generation_and_memory_usage | Verifies the agent generates responses and maintains conversation memory. |
"""

import asyncio
from unittest.mock import AsyncMock, Mock

import pytest
from langchain.chat_models import init_chat_model
from langchain.memory import ConversationBufferMemory
from langchain_core.messages import AIMessage, HumanMessage


class AsyncOllamaAgentWithMemory:
    """A minimal async agent that uses Ollama and conversation memory."""

    def __init__(self, model=None, model_name="llama3"):
        self.model = model or init_chat_model("ollama", model=model_name)
        self.memory = ConversationBufferMemory(return_messages=True)

    async def run(self, user_input):
        history = self.memory.load_memory_variables({})["history"]
        messages = [*history, HumanMessage(content=user_input)]
        response = await self.model.ainvoke(messages)
        self.memory.save_context({"input": user_input}, {"output": response.content})
        return response.content


@pytest.mark.asyncio
async def test_agent_response_generation_and_memory_usage():
    """Verify the agent generates a response and stores conversation history."""
    mock_model = Mock()
    mock_model.ainvoke = AsyncMock(return_value=AIMessage(content="Test response"))

    agent = AsyncOllamaAgentWithMemory(model=mock_model)

    # First turn
    response = await agent.run("Hello")
    assert response == "Test response"

    # The model should have been called once with a single human message
    mock_model.ainvoke.assert_awaited_once()
    args, _ = mock_model.ainvoke.await_args
    messages = args[0]
    assert len(messages) == 1
    assert isinstance(messages[0], HumanMessage)
    assert messages[0].content == "Hello"

    # Memory should now contain the user and AI messages
    history = agent.memory.load_memory_variables({})["history"]
    assert len(history) == 2
    assert isinstance(history[0], HumanMessage)
    assert history[0].content == "Hello"
    assert isinstance(history[1], AIMessage)
    assert history[1].content == "Test response"

    # Second turn: the model should receive the previous history
    mock_model.ainvoke.reset_mock()
    mock_model.ainvoke.return_value = AIMessage(content="Second response")

    response = await agent.run("How are you?")
    assert response == "Second response"

    mock_model.ainvoke.assert_awaited_once()
    args, _ = mock_model.ainvoke.await_args
    messages = args[0]
    assert len(messages) == 3  # Human, AI, Human
    assert messages[0].content == "Hello"
    assert messages[1].content == "Test response"
    assert messages[2].content == "How are you?"

    # Memory now has four messages
    history = agent.memory.load_memory_variables({})["history"]
    assert len(history) == 4


if __name__ == "__main__":
    asyncio.run(test_agent_response_generation_and_memory_usage())
