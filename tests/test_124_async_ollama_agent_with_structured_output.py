"""Unit tests for the async Ollama agent with structured output example."""

import asyncio
import os
from typing import Any, Dict
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from langchain_core.language_models.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field, ValidationError

# Define the expected structured output schema
class AgentResponse(BaseModel):
    """Structured response from the agent."""
    answer: str = Field(description="The answer to the query")
    confidence: float = Field(description="Confidence score between 0 and 1")

# Helper to create the agent (simulating the example)
async def run_agent(query: str) -> AgentResponse:
    """Run the agent with the given query."""
    # Use provider-agnostic init_chat_model
    model = init_chat_model(model="ollama", provider="ollama")
    prompt = ChatPromptTemplate.from_messages(
        [
            SystemMessage(content="You are a helpful assistant."),
            HumanMessage(content=query),
        ]
    )
    chain = prompt | model.with_structured_output(AgentResponse)
    result = await chain.ainvoke({})
    return result

# Test: async_ollama_agent_returns_structured_output
@pytest.mark.asyncio
async def test_async_ollama_agent_returns_structured_output():
    """Test that the agent returns a correctly structured output."""
    # Mock the model and its structured output chain
    mock_model = MagicMock()
    mock_chain = AsyncMock()
    mock_chain.ainvoke.return_value = AgentResponse(answer="Paris", confidence=0.95)
    mock_model.with_structured_output.return_value = mock_chain

    # Patch init_chat_model to return the mock model
    with patch("langchain_core.language_models.chat_models.init_chat_model", return_value=mock_model):
        result = await run_agent("What is the capital of France?")
        assert isinstance(result, AgentResponse)
        assert result.answer == "Paris"
        assert result.confidence == 0.95

# Test: async_ollama_agent_handles_invalid_structure
@pytest.mark.asyncio
async def test_async_ollama_agent_handles_invalid_structure():
    """Test that the agent raises an error when the model returns invalid structure."""
    mock_model = MagicMock()
    mock_chain = AsyncMock()
    # Simulate a response that doesn't match the schema (confidence as string)
    mock_chain.ainvoke.return_value = {"answer": "Paris", "confidence": "high"}
    mock_model.with_structured_output.return_value = mock_chain

    with patch("langchain_core.language_models.chat_models.init_chat_model", return_value=mock_model):
        with pytest.raises(ValidationError):
            await run_agent("What is the capital of France?")

# Demo block
if __name__ == "__main__":
    # This block demonstrates a simple usage with a mocked model
    async def demo():
        mock_model = MagicMock()
        mock_chain = AsyncMock()
        mock_chain.ainvoke.return_value = AgentResponse(answer="Demo answer", confidence=0.8)
        mock_model.with_structured_output.return_value = mock_chain
        with patch("langchain_core.language_models.chat_models.init_chat_model", return_value=mock_model):
            result = await run_agent("Test query")
            print(f"Answer: {result.answer}, Confidence: {result.confidence}")

    asyncio.run(demo())
