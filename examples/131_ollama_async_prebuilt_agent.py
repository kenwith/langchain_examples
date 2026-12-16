"""
Example: Prebuilt LangGraph Agent with Ollama (Async)

| Field | Value |
|-------|-------|
| Example | 131_ollama_async_prebuilt_agent.py |
| Provider | Ollama |
| Model | llama3.2 (default) |
| Description | Demonstrates the prebuilt LangGraph agent using Ollama asynchronously. |
"""

import asyncio
import os

from langchain.chat_models import init_chat_model
from langgraph.prebuilt import create_agent


def build_agent():
    """Build a prebuilt LangGraph agent using Ollama via init_chat_model."""
    model = init_chat_model(
        model=os.getenv("OLLAMA_MODEL", "llama3.2"),
        model_provider="ollama",
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
    )
    return create_agent(model=model)


async def run_example() -> None:
    """Invoke the prebuilt agent asynchronously and print the final answer."""
    agent = build_agent()
    question = "Explain what LangGraph is in two sentences."
    result = await agent.ainvoke(
        {"messages": [{"role": "user", "content": question}]}
    )
    answer = result["messages"][-1].content
    print(answer)


if __name__ == "__main__":
    asyncio.run(run_example())
