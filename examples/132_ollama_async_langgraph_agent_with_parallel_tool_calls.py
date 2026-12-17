"""
Description:
This example demonstrates an async LangGraph agent that can make parallel tool calls
using Ollama as the underlying chat model. The agent is built with LangGraph's
StateGraph, uses an asynchronous agent node to decide when to call tools, and an
asynchronous tool node that executes multiple tool calls concurrently via
asyncio.gather. It showcases the integration of Ollama with LangChain's
provider-agnostic init_chat_model and the ability to handle multiple tool
invocations in a single step.

Setup:
- Install required packages: `langchain`, `langgraph`, `langchain-ollama`, `langchain-core`.
- Ensure Ollama is running locally with a model (e.g., `llama3.1`). If a different base URL
  is used, set the `OLLAMA_BASE_URL` environment variable accordingly.
- This example uses simple arithmetic tools (multiply and add) to avoid external API calls.

Usage:
Run the script directly. The agent will process a prompt that requires two separate
arithmetic operations, executing them in parallel and returning both results.

Note: This example is for demonstration purposes; the model may occasionally produce
incorrect answers, especially with arithmetic, but the parallel tool-calling mechanism
is the focus.
"""

import asyncio
import os
from typing import TypedDict

from langchain.chat_models import init_chat_model
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolExecutor

# Define tools
@tool
def multiply(a: int, b: int) -> int:
    """Multiply two integers."""
    return a * b

@tool
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b

# Initialize the model and bind tools
# Provider-agnostic initialization; Ollama is the provider.
# The model name can be changed, e.g., to "llama3", "mistral", etc.
model = init_chat_model(
    provider="ollama",
    model=os.getenv("OLLAMA_MODEL", "llama3.1"),
    temperature=0,
    base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
)

tools = [multiply, add]
model_with_tools = model.bind_tools(tools)

# Define the graph state
class AgentState(TypedDict):
    messages: list[BaseMessage]

# Define the agent node (decides to call tools or return final answer)
async def agent_node(state: AgentState) -> dict:
    """Async node that decides whether to call tools or produce a final answer."""
    messages = state["messages"]
    response = await model_with_tools.ainvoke(messages)
    # Return the response message to be added to the state
    return {"messages": [response]}

# Define the tool node (executes tool calls in parallel)
async def tool_node(state: AgentState) -> dict:
    """Async node that executes tool calls concurrently."""
    messages = state["messages"]
    # Find the last AIMessage that contains tool calls
    last_ai_message = messages[-1]
    tool_calls = last_ai_message.tool_calls

    # Execute all tool calls in parallel
    results = await asyncio.gather(
        *[ToolExecutor(tools).ainvoke(tc) for tc in tool_calls]
    )

    # Convert results to ToolMessage and append to state
    tool_messages = []
    for tc, result in zip(tool_calls, results):
        tool_message = {
            "role": "tool",
            "content": str(result),
            "name": tc["name"],
            "tool_call_id": tc["id"],
        }
        tool_messages.append(tool_message)
    return {"messages": tool_messages}

# Build the graph
def should_continue(state: AgentState) -> str:
    """Determine whether to continue to tool node or end."""
    last_message = state["messages"][-1]
    if hasattr(last_message, "tool_calls") and len(last_message.tool_calls) > 0:
        return "continue"
    return "end"

workflow = StateGraph(AgentState)

# Define nodes
workflow.add_node("agent", agent_node)
workflow.add_node("tools", tool_node)

# Set entry point
workflow.set_entry_point("agent")

# Add conditional edges
workflow.add_conditional_edges(
    "agent",
    should_continue,
    {
        "continue": "tools",
        "end": END,
    },
)

# Add edge from tools back to agent
workflow.add_edge("tools", "agent")

# Compile the graph
app = workflow.compile()

async def run_agent(prompt: str):
    """Run the agent with a given prompt."""
    inputs = {
        "messages": [
            SystemMessage(content="You are a helpful assistant that can perform arithmetic."),
            HumanMessage(content=prompt),
        ]
    }
    async for output in app.astream(inputs):
        for key, value in output.items():
            if key == "agent":
                # Print the agent's message content or tool calls
                for msg in value["messages"]:
                    if hasattr(msg, "tool_calls") and msg.tool_calls:
                        print(f"Agent is calling tools: {msg.tool_calls}")
                    else:
                        print(f"Agent: {msg.content}")
            elif key == "tools":
                for msg in value["messages"]:
                    print(f"Tool result: {msg.content}")

if __name__ == "__main__":
    # Example prompt requiring two parallel tool calls
    prompt = "What is 3 * 4 and also 5 + 6? Please answer both."
    asyncio.run(run_agent(prompt))
