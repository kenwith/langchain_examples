"""Tests for the async Ollama plan-and-execute example.

| Test | Description |
|------|-------------|
| test_graph_construction | Verifies the plan-and-execute graph is built with the expected nodes. |
| test_execution | Verifies the async execution returns the expected final answer. |
"""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from langchain_core.messages import AIMessage

try:
    from examples.ollama_async_langgraph_plan_and_execute import build_graph
except ImportError:
    pytest.skip("Example module not available", allow_module_level=True)


def _make_async_fake_model(responses):
    """Create a mock chat model with an async invoke method."""
    model = MagicMock()
    model.ainvoke = AsyncMock(side_effect=responses)
    return model


def test_graph_construction():
    """Verify that the plan-and-execute graph contains the expected nodes."""
    with patch("examples.ollama_async_langgraph_plan_and_execute.init_chat_model") as mock_init:
        mock_init.return_value = _make_async_fake_model([AIMessage(content="plan")])
        graph = build_graph()
        graph_structure = graph.get_graph()
        node_names = set(graph_structure.nodes.keys())
        assert {"plan", "execute"}.issubset(node_names)


@pytest.mark.asyncio
async def test_execution():
    """Verify that the async execution produces the expected final answer."""
    responses = [
        AIMessage(content="Step 1: Solve the problem"),
        AIMessage(content="Executed step 1"),
        AIMessage(content="Final answer: 42"),
    ]
    with patch("examples.ollama_async_langgraph_plan_and_execute.init_chat_model") as mock_init:
        mock_init.return_value = _make_async_fake_model(responses)
        graph = build_graph()
        result = await graph.ainvoke({"input": "What is 6*7?"})
        output = result.get("output") or result.get("final_output") or result.get("response")
        assert output is not None
        assert "Final answer: 42" in output


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
