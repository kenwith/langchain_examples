"""Example: Async Agent with Tools and Memory.

This example demonstrates an asynchronous agent that combines a custom tool
with conversation memory. The agent uses a provider-agnostic chat model
initialized with init_chat_model and an executor that supports async calls.
Credentials are read from environment variables only.
"""

# | Component | Description |
# |-----------|-------------|
# | Model | init_chat_model, provider and model name from environment variables |
# | Tool | add_numbers: adds two integers |
# | Memory | ConversationBufferMemory with return_messages=True |
# | Async | AgentExecutor.arun invoked via asyncio.run |

import asyncio
import os

from langchain.agents import AgentType, initialize_agent
from langchain.chat_models import init_chat_model
from langchain.memory import ConversationBufferMemory
from langchain.tools import tool


@tool
def add_numbers(a: int, b: int) -> int:
    """Add two integers and return the sum."""
    return a + b


async def run_agent_demo() -> None:
    """Run the async agent demo with two turns to show memory."""
    model = init_chat_model(
        model=os.getenv("CHAT_MODEL_NAME", "gpt-4o-mini"),
        model_provider=os.getenv("CHAT_MODEL_PROVIDER", "openai"),
        temperature=0,
    )

    memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)

    agent_executor = initialize_agent(
        tools=[add_numbers],
        llm=model,
        agent=AgentType.CHAT_CONVERSATIONAL_REACT_DESCRIPTION,
        memory=memory,
        verbose=True,
    )

    first_response = await agent_executor.arun("What is 2 + 3?")
    print("First response:", first_response)

    second_response = await agent_executor.arun("Now add 4 to the previous result.")
    print("Second response:", second_response)


if __name__ == "__main__":
    asyncio.run(run_agent_demo())
