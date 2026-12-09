"""Example 118: Async Agent with Structured Output.

This example demonstrates how to build an asynchronous agent using LangGraph's
`create_agent` with tool calling, and how to enforce a Pydantic-validated
structured response via the `response_format` parameter.

The agent uses a simple tool that returns the current UTC time, and the final
output is a Pydantic model containing both the answer and the timestamp.
"""

import asyncio
import os
from datetime import datetime
from typing import Any, Dict

from langchain.chat_models import init_chat_model
from langchain_core.tools import tool
from langgraph.prebuilt import create_agent
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Structured output schema
# ---------------------------------------------------------------------------
class AnswerWithTime(BaseModel):
    """Pydantic model for the agent's structured response."""

    answer: str = Field(description="The answer to the user's question.")
    current_time: str = Field(description="The current UTC time in ISO format.")


# ---------------------------------------------------------------------------
# Tool definitions
# ---------------------------------------------------------------------------
@tool
def get_current_time() -> str:
    """Return the current UTC time as an ISO-formatted string."""
    return datetime.utcnow().isoformat()


# ---------------------------------------------------------------------------
# Agent construction
# ---------------------------------------------------------------------------
def build_agent() -> Any:
    """
    Build an async agent with a tool and a structured output format.

    Returns:
        A compiled LangGraph agent.
    """
    # Initialize a provider-agnostic chat model.
    # The model is selected via environment variables (e.g., OPENAI_API_KEY).
    model = init_chat_model(
        model="gpt-4o",  # Replace with any supported model identifier.
        temperature=0,
        api_key=os.getenv("OPENAI_API_KEY"),  # Or use other provider keys.
    )

    # Create the agent with the tool and the structured output schema.
    agent = create_agent(
        model=model,
        tools=[get_current_time],
        response_format=AnswerWithTime,
    )
    return agent


# ---------------------------------------------------------------------------
# Async execution
# ---------------------------------------------------------------------------
async def run_agent(question: str) -> AnswerWithTime:
    """
    Run the agent asynchronously and return the structured response.

    Args:
        question: The user's question.

    Returns:
        An instance of AnswerWithTime.
    """
    agent = build_agent()
    result = await agent.ainvoke({"messages": [{"role": "user", "content": question}]})

    # The structured response is stored under the 'structured_response' key.
    structured = result.get("structured_response")
    if not structured:
        raise ValueError("Agent did not return a structured response.")

    # Parse the dict into the Pydantic model.
    return AnswerWithTime(**structured)


# ---------------------------------------------------------------------------
# Main demo
# ---------------------------------------------------------------------------
async def main() -> None:
    """Run a simple demo of the async agent."""
    question = "What is the current time?"
    print(f"Question: {question}")

    response = await run_agent(question)
    print(f"Answer: {response.answer}")
    print(f"Current time: {response.current_time}")


if __name__ == "__main__":
    asyncio.run(main())
