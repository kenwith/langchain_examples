"""Tests for the Ollama async LangGraph agent with parallel tool calls example."""

import asyncio
import os
import urllib.request

import pytest
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

# Test: Ollama Async LangGraph Agent with Parallel Tool Calls
# ---------------------------------------------------------------------------


@tool
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b


@tool
def multiply(a: int, b: int) -> int:
    """Multiply two integers."""
    return a * b


def _ollama_available() -> bool:
    """Return True if the Ollama server is reachable."""
    try:
        urllib.request.urlopen("http://localhost:11434/api/tags", timeout=2)
        return True
    except Exception:
        return False


def _build_agent():
    """Build the async LangGraph agent with parallel tool calls."""
    model = init_chat_model(
        model=os.getenv("OLLAMA_MODEL", "llama3.1"),
        provider="ollama",
    )
    model_with_tools = model.bind_tools([add, multiply])

    async def agent(state):
        return {"messages": [await model_with_tools.ainvoke(state["messages"])]}

    workflow = StateGraph(MessagesState)
    workflow.add_node("agent", agent)
    workflow.add_node("tools", ToolNode([add, multiply]))
    workflow.add_edge(START, "agent")
    workflow.add_conditional_edges("agent", tools_condition, {"tools": "tools", END: END})
    workflow.add_edge("tools", "agent")
    return workflow.compile()


@pytest.mark.asyncio
@pytest.mark.skipif(not _ollama_available(), reason="Ollama server is not running")
async def test_parallel_tool_calls() -> None:
    """Verify that the agent can execute multiple tools in parallel."""
    app = _build_agent()
    query = "What is 3 plus 4 and 5 times 6?"
    result = await app.ainvoke({"messages": [HumanMessage(content=query)]})

    tool_messages = [msg for msg in result["messages"] if isinstance(msg, ToolMessage)]
    tool_names = [msg.name for msg in tool_messages]

    assert "add" in tool_names
    assert "multiply" in tool_names
    assert len(tool_messages) >= 2


if __name__ == "__main__":
    async def main() -> None:
        if not _ollama_available():
            print("Ollama server is not available. Start Ollama and retry.")
            return
        app = _build_agent()
        query = "What is 3 plus 4 and 5 times 6?"
        result = await app.ainvoke({"messages": [HumanMessage(content=query)]})
        print(result["messages"][-1].content)

    asyncio.run(main())
