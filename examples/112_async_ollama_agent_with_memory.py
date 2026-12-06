"""
| Header    | Value                                      |
|-----------|--------------------------------------------|
| Title     | Async Ollama Agent with Memory             |
| Purpose   | Demonstrate an async agent using Ollama    |
|           | with conversational memory.                |
| Provider  | Ollama (via init_chat_model)               |
| Model     | Configurable via OLLAMA_MODEL env var      |
| Tools     | get_current_time                           |
| Memory    | MemorySaver (in-memory checkpointer)       |
"""

import asyncio
import os
from datetime import datetime

from langchain.chat_models import init_chat_model
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import create_agent


def get_chat_model():
    """Create a chat model using provider-agnostic init_chat_model."""
    provider = os.getenv("OLLAMA_PROVIDER", "ollama")
    model = os.getenv("OLLAMA_MODEL", "llama3.1")
    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    return init_chat_model(model, provider=provider, base_url=base_url)


@tool
def get_current_time() -> str:
    """Return the current date and time in ISO format."""
    return datetime.now().isoformat()


def build_agent():
    """Build an async agent with conversational memory."""
    model = get_chat_model()
    tools = [get_current_time]
    memory = MemorySaver()
    agent = create_agent(
        model=model,
        tools=tools,
        checkpointer=memory,
        system_prompt="You are a helpful assistant.",
    )
    return agent


async def run_demo():
    """Run a short demo that exercises conversational memory."""
    agent = build_agent()
    config = {"configurable": {"thread_id": "demo-thread"}}

    first_response = await agent.ainvoke(
        {"messages": [{"role": "user", "content": "My favorite color is teal."}]},
        config,
    )
    print("User: My favorite color is teal.")
    print("Assistant:", first_response["messages"][-1].content)

    second_response = await agent.ainvoke(
        {"messages": [{"role": "user", "content": "What is my favorite color?"}]},
        config,
    )
    print("User: What is my favorite color?")
    print("Assistant:", second_response["messages"][-1].content)


def main():
    """Entry point for the demo."""
    asyncio.run(run_demo())


if __name__ == "__main__":
    main()
