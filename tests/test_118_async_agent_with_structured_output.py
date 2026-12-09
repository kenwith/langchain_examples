"""
Tests for examples/118_async_agent_with_structured_output.py.
"""

import importlib.util
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# ---------------------------------------------------------------------------
# Helper: load the example module
# ---------------------------------------------------------------------------

def _load_example_module():
    """Load the example module from its file path."""
    path = Path(__file__).parent.parent / "examples" / "118_async_agent_with_structured_output.py"
    spec = importlib.util.spec_from_file_location("example_118", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_structured_output_parsing():
    """
    Verify that the agent's final response is correctly parsed into a structured output.
    """
    example = _load_example_module()

    # Mock the chat model to return a final answer with a JSON string
    mock_model = AsyncMock()
    mock_model.ainvoke.return_value = MagicMock(
        content='{"name": "Alice", "age": 30}'
    )

    # Mock the tool to prevent actual execution
    mock_tool = AsyncMock()
    mock_tool.name = "dummy_tool"
    mock_tool.ainvoke.return_value = "tool result"

    # Patch the model and tool in the example module
    with patch.object(example, "init_chat_model", return_value=mock_model), \
         patch.object(example, "tool", mock_tool):
        result = await example.run_agent()

    # Assert the result is a Pydantic model with the expected fields
    assert result.name == "Alice"
    assert result.age == 30


@pytest.mark.asyncio
async def test_tool_invocation():
    """
    Verify that the agent invokes the tool with the correct arguments.
    """
    example = _load_example_module()

    # Mock the chat model to simulate a tool call and then a final answer
    mock_model = AsyncMock()
    mock_model.ainvoke.side_effect = [
        MagicMock(
            tool_calls=[{"name": "dummy_tool", "args": {"query": "test"}}]
        ),
        MagicMock(content='{"name": "Bob", "age": 25}'),
    ]

    # Mock the tool to capture calls
    mock_tool = AsyncMock()
    mock_tool.name = "dummy_tool"
    mock_tool.ainvoke.return_value = "tool result"

    # Patch the model and tool in the example module
    with patch.object(example, "init_chat_model", return_value=mock_model), \
         patch.object(example, "tool", mock_tool):
        result = await example.run_agent()

    # Assert the tool was called with the expected arguments
    mock_tool.ainvoke.assert_awaited_once_with({"query": "test"})

    # Assert the final structured output
    assert result.name == "Bob"
    assert result.age == 25


# ---------------------------------------------------------------------------
# Demo block
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
