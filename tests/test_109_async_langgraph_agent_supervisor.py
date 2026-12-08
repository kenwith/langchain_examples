"""Mock-based tests for the async LangGraph agent supervisor example."""

import asyncio
from unittest.mock import AsyncMock, patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from examples.async_langgraph_agent_supervisor import build_supervisor_graph


# Test: Supervisor routes to a worker when a tool call is requested
@pytest.mark.asyncio
async def test_supervisor_routes_to_worker():
    """Verify the supervisor delegates to a worker and returns its output."""
    # Mock the supervisor model to request a tool call to "worker_a"
    supervisor_mock = AsyncMock(return_value=AIMessage(
        content="",
        tool_calls=[{"name": "worker_a", "args": {"query": "test"}, "id": "call_1"}]
    ))
    # Mock the worker model to return a final answer
    worker_mock = AsyncMock(return_value=AIMessage(content="Worker A response"))

    graph = build_supervisor_graph(
        supervisor_model=supervisor_mock,
        worker_models={"worker_a": worker_mock}
    )

    result = await graph.ainvoke({"messages": [HumanMessage(content="Hello")]})
    assert "Worker A response" in result["messages"][-1].content


# Test: Supervisor returns its own answer when no worker is needed
@pytest.mark.asyncio
async def test_supervisor_handles_no_workers():
    """Verify the supervisor answers directly when no tool call is issued."""
    supervisor_mock = AsyncMock(return_value=AIMessage(content="Direct answer"))

    graph = build_supervisor_graph(
        supervisor_model=supervisor_mock,
        worker_models={}
    )

    result = await graph.ainvoke({"messages": [HumanMessage(content="Hi")]})
    assert result["messages"][-1].content == "Direct answer"


# Test: Supervisor handles multiple workers and picks the correct one
@pytest.mark.asyncio
async def test_supervisor_selects_correct_worker():
    """Verify the supervisor routes to the worker specified by the tool call."""
    supervisor_mock = AsyncMock(return_value=AIMessage(
        content="",
        tool_calls=[{"name": "worker_b", "args": {"query": "data"}, "id": "call_2"}]
    ))
    worker_a_mock = AsyncMock(return_value=AIMessage(content="Worker A"))
    worker_b_mock = AsyncMock(return_value=AIMessage(content="Worker B"))

    graph = build_supervisor_graph(
        supervisor_model=supervisor_mock,
        worker_models={"worker_a": worker_a_mock, "worker_b": worker_b_mock}
    )

    result = await graph.ainvoke({"messages": [HumanMessage(content="Need data")]})
    assert "Worker B" in result["messages"][-1].content
    worker_a_mock.assert_not_awaited()
    worker_b_mock.assert_awaited_once()


# Test: Supervisor gracefully handles unknown worker names
@pytest.mark.asyncio
async def test_supervisor_unknown_worker_falls_back():
    """Verify the supervisor falls back to its own reasoning for unknown workers."""
    supervisor_mock = AsyncMock(return_value=AIMessage(
        content="",
        tool_calls=[{"name": "unknown_worker", "args": {}, "id": "call_3"}]
    ))
    # The supervisor should not call any worker and instead produce a fallback answer
    fallback_mock = AsyncMock(return_value=AIMessage(content="Fallback answer"))

    graph = build_supervisor_graph(
        supervisor_model=supervisor_mock,
        worker_models={}
    )

    result = await graph.ainvoke({"messages": [HumanMessage(content="Hello")]})
    assert "Fallback answer" in result["messages"][-1].content


# Test: Async execution completes without blocking
def test_async_graph_runs_in_event_loop():
    """Verify the graph runs asynchronously and completes."""
    supervisor_mock = AsyncMock(return_value=AIMessage(content="Final"))
    graph = build_supervisor_graph(
        supervisor_model=supervisor_mock,
        worker_models={}
    )

    async def run():
        return await graph.ainvoke({"messages": [HumanMessage(content="Test")]})

    result = asyncio.run(run())
    assert result["messages"][-1].content == "Final"


# Demo block for local execution
if __name__ == "__main__":
    # Simple demonstration using mocked models
    async def demo():
        supervisor_mock = AsyncMock(return_value=AIMessage(
            content="",
            tool_calls=[{"name": "worker_a", "args": {"query": "demo"}, "id": "demo_call"}]
        ))
        worker_mock = AsyncMock(return_value=AIMessage(content="Demo worker response"))
        graph = build_supervisor_graph(
            supervisor_model=supervisor_mock,
            worker_models={"worker_a": worker_mock}
        )
        result = await graph.ainvoke({"messages": [HumanMessage(content="Run demo")]})
        print("Demo result:", result["messages"][-1].content)

    asyncio.run(demo())
