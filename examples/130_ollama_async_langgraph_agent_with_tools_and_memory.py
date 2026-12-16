"""
Async LangGraph Agent with Ollama, Tools, and Memory
====================================================

+------------------------+--------------------------------------------------+
| Field                  | Value                                            |
+========================+==================================================+
| Provider               | Ollama                                           |
| Model                  | llama3.1 (configurable via OLLAMA_MODEL)         |
| Agent Framework        | LangGraph                                        |
| Memory                 | MemorySaver (thread-scoped)                      |
| Tools                  | get_current_time, add_numbers                    |
| Async                  | Yes                                              |
+------------------------+--------------------------------------------------+

This example builds an asynchronous LangGraph agent that uses an Ollama
model, exposes a couple of tools, and keeps conversation memory through
a checkpointer. The agent is invoked with a thread ID so that follow-up
messages refer to the same conversation state.
"""

import asyncio
import os
from datetime import datetime

from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import create_agent


@tool
def get_current_time() -> str:
    """Returns the current date and time in ISO format."""
    return datetime.now().isoformat()


@tool
def add_numbers(a: float, b: float) -> float:
    """Adds two numbers and returns the result."""
    return a + b


def build_agent():
    """Builds an async LangGraph agent with Ollama, tools, and memory."""
    model = init_chat_model(
        model=os.getenv("OLLAMA_MODEL", "llama3.1"),
        provider="ollama",
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        temperature=0,
    )

    tools = [get_current_time, add_numbers]
    checkpointer = MemorySaver()

    agent = create_agent(
        model=model,
        tools=tools,
        checkpointer=checkpointer,
    )
    return agent


async def main() -> None:
    """Runs a command-line demo of the async agent."""
    agent = build_agent()
    config = {"configurable": {"thread_id": "demo-thread"}}

    print("Agent ready. Ask about the time or add numbers.")
    print("Type 'exit' or 'quit' to end the conversation.\n")

    while True:
        user_input = input("You: ")
        if user_input.lower() in {"exit", "quit"}:
            break

        result = await agent.ainvoke(
            {"messages": [HumanMessage(content=user_input)]},
            config=config,
        )

        response = result["messages"][-1].content
        if isinstance(response, list):
            response = "".join(
                str(part.get("text", "")) for part in response if isinstance(part, dict)
            )

        print(f"Agent: {response}\n")


if __name__ == "__main__":
    asyncio.run(main())
