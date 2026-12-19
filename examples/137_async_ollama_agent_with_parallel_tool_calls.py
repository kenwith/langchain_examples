"""137. Async Ollama Agent with Parallel Tool Calls

This example demonstrates how to create an async agent using Ollama
that executes multiple tool calls in parallel. It mirrors the
non-Ollama version but uses Ollama's chat model.
"""

import asyncio
import os
from datetime import datetime

from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain_core.tools import tool


@tool
def get_current_time() -> str:
    """Return the current date and time."""
    return datetime.now().isoformat()


@tool
def multiply(a: int, b: int) -> int:
    """Multiply two integers."""
    return a * b


async def main() -> None:
    """Run the async agent with parallel tool calls."""
    # Initialize the chat model using the provider-agnostic helper.
    # The provider and model can be overridden via environment variables.
    llm = init_chat_model(
        model=os.getenv("OLLAMA_MODEL", "llama3.1"),
        provider="ollama",
        temperature=0,
    )

    # Create an agent with the tools and a system prompt that encourages
    # parallel tool invocations when multiple pieces of information are needed.
    agent = create_agent(
        llm,
        tools=[get_current_time, multiply],
        system_prompt=(
            "You are a helpful assistant. Use the provided tools to answer the user's query. "
            "If you need multiple pieces of information, call the tools in parallel."
        ),
    )

    query = "What is the current time and what is 3 times 4?"
    response = await agent.ainvoke({"input": query})

    print(response["output"])


if __name__ == "__main__":
    asyncio.run(main())
