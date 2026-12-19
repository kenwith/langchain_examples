# | # | Example | Description |
# | 136 | async_agent_with_parallel_tool_calls | An async agent that invokes multiple tools in parallel using a provider-agnostic chat model. |

"""Async Agent with Parallel Tool Calls.

This example shows how to build an asynchronous agent that invokes multiple
tools in parallel using a provider-agnostic chat model. The agent is created
with ``create_tool_calling_agent`` and executed with ``AgentExecutor``. The
tools are plain async functions decorated with ``@tool``.

The example uses ``init_chat_model`` to support any chat model provider. Set
the ``CHAT_MODEL`` environment variable to choose a model (e.g., ``gpt-4o``,
``claude-3-5-sonnet-20241022``). Optionally set ``CHAT_MODEL_PROVIDER`` to
explicitly select a provider.
"""

import asyncio
import os
import time

from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import tool


@tool
async def slow_add(a: int, b: int) -> int:
    """Add two integers after a 1-second delay to simulate a slow operation."""
    await asyncio.sleep(1)
    return a + b


@tool
async def slow_multiply(a: int, b: int) -> int:
    """Multiply two integers after a 1-second delay to simulate a slow operation."""
    await asyncio.sleep(1)
    return a * b


async def main() -> None:
    """Run the async agent with parallel tool calls."""
    model = init_chat_model(
        os.getenv("CHAT_MODEL", "gpt-4o"),
        model_provider=os.getenv("CHAT_MODEL_PROVIDER"),
        temperature=0,
    )

    tools = [slow_add, slow_multiply]
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a helpful assistant. When the user asks for multiple "
                "independent calculations, call the tools in parallel.",
            ),
            ("human", "{input}"),
            ("placeholder", "{agent_scratchpad}"),
        ]
    )

    agent = create_tool_calling_agent(model, tools, prompt)
    agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

    start = time.perf_counter()
    result = await agent_executor.ainvoke(
        {
            "input": "What is 123 + 456 and 789 * 101? "
            "Calculate both using the provided tools."
        }
    )
    elapsed = time.perf_counter() - start

    print(f"\nAnswer: {result['output']}")
    print(f"Elapsed time: {elapsed:.2f} seconds")


if __name__ == "__main__":
    asyncio.run(main())
