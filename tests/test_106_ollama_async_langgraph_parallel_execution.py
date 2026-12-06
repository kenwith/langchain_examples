"""
Unit tests for Example 106: Ollama async LangGraph parallel execution.

This module verifies that a LangGraph graph with parallel nodes executes
correctly when using ChatOllama. The tests mock ChatOllama to avoid requiring
a local Ollama server.

| Test | Description |
|------|-------------|
| test_parallel_nodes_execute_concurrently | Verifies that node_a and node_b run concurrently. |
| test_parallel_nodes_return_combined_output | Verifies that the graph returns a combined output. |
"""

import asyncio
from typing import TypedDict, List
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from langchain.chat_models import init_chat_model
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import StateGraph, START, END


class GraphState(TypedDict):
    messages: List


def build_graph(model):
    """Build a LangGraph graph with two parallel nodes and a combine node."""
    async def node_a(state):
        response = await model.ainvoke([HumanMessage(content="Node A")])
        return {"messages": [response]}

    async def node_b(state):
        response = await model.ainvoke([HumanMessage(content="Node B")])
        return {"messages": [response]}

    async def combine(state):
        response = await model.ainvoke(state["messages"])
        return {"messages": [response]}

    graph = StateGraph(GraphState)
    graph.add_node("node_a", node_a)
    graph.add_node("node_b", node_b)
    graph.add_node("combine", combine)
    graph.add_edge(START, "node_a")
    graph.add_edge(START, "node_b")
    graph.add_edge("node_a", "combine")
    graph.add_edge("node_b", "combine")
    graph.add_edge("combine", END)
    return graph.compile()


def test_parallel_nodes_execute_concurrently():
    """Verify that node_a and node_b execute concurrently."""
    active = []
    max_active = [0]

    async def ainvoke_side_effect(messages):
        active.append(1)
        max_active[0] = max(max_active[0], len(active))
        await asyncio.sleep(0.05)
        active.pop()
        return AIMessage(content="Mock response")

    mock_instance = MagicMock()
    mock_instance.ainvoke = AsyncMock(side_effect=ainvoke_side_effect)
    mock_class = MagicMock(return_value=mock_instance)

    with patch("langchain_ollama.ChatOllama", mock_class):
        model = init_chat_model(model="llama3", provider="ollama")
        graph = build_graph(model)
        result = asyncio.run(graph.ainvoke({"messages": []}))

    assert max_active[0] == 2
    assert len(result["messages"]) == 3


def test_parallel_nodes_return_combined_output():
    """Verify that the graph returns a combined output from parallel nodes."""
    mock_instance = MagicMock()
    mock_instance.ainvoke = AsyncMock(return_value=AIMessage(content="Combined response"))
    mock_class = MagicMock(return_value=mock_instance)

    with patch("langchain_ollama.ChatOllama", mock_class):
        model = init_chat_model(model="llama3", provider="ollama")
        graph = build_graph(model)
        result = asyncio.run(graph.ainvoke({"messages": []}))

    assert len(result["messages"]) == 3
    assert result["messages"][-1].content == "Combined response"
    assert mock_instance.ainvoke.await_count == 3


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
