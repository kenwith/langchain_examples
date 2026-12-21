import asyncio
import json
from unittest.mock import AsyncMock

import pytest

# Example 136: Async agent with parallel tool calls
# These tests verify that tool calls are executed in parallel and that the output is parsed correctly.

# Assume we have an async function that runs tools in parallel and returns a JSON string.
async def run_parallel_tools(query, tools):
    """Run multiple tools in parallel and return the combined output as JSON."""
    # Use asyncio.gather to run tools concurrently
    results = await asyncio.gather(*[tool(query) for tool in tools])
    # Combine results into a dictionary
    return json.dumps({"results": results})

# Sample async tool functions
async def tool_a(query):
    await asyncio.sleep(0.1)
    return f"tool_a: {query}"

async def tool_b(query):
    await asyncio.sleep(0.1)
    return f"tool_b: {query}"

async def tool_c(query):
    await asyncio.sleep(0.1)
    return f"tool_c: {query}"

# Test: tools should run in parallel (elapsed time less than sum of individual sleeps)
@pytest.mark.asyncio
async def test_parallel_tool_execution():
    tools = [tool_a, tool_b, tool_c]
    start = asyncio.get_event_loop().time()
    result_json = await run_parallel_tools("test", tools)
    elapsed = asyncio.get_event_loop().time() - start
    # Since they run in parallel, total time should be ~0.1s, not 0.3s
    assert elapsed < 0.2, f"Tools did not run in parallel, elapsed={elapsed}"

    # Also verify the result contains all tool outputs
    result = json.loads(result_json)
    assert "tool_a" in result["results"][0]
    assert "tool_b" in result["results"][1]
    assert "tool_c" in result["results"][2]

# Test: output parsing should correctly parse the JSON result
@pytest.mark.asyncio
async def test_output_parsing():
    tools = [tool_a, tool_b, tool_c]
    result_json = await run_parallel_tools("query", tools)
    # This should be a valid JSON string
    parsed = json.loads(result_json)
    assert isinstance(parsed, dict)
    assert "results" in parsed
    assert len(parsed["results"]) == 3

# Test: verify that tools are actually called (using mocks)
@pytest.mark.asyncio
async def test_tool_calls_are_made():
    mock_tool_a = AsyncMock(return_value="A")
    mock_tool_b = AsyncMock(return_value="B")
    mock_tool_c = AsyncMock(return_value="C")
    tools = [mock_tool_a, mock_tool_b, mock_tool_c]
    result_json = await run_parallel_tools("anything", tools)
    # Each tool should be called exactly once
    mock_tool_a.assert_awaited_once()
    mock_tool_b.assert_awaited_once()
    mock_tool_c.assert_awaited_once()
    # The result should contain all outputs
    parsed = json.loads(result_json)
    assert parsed["results"] == ["A", "B", "C"]
