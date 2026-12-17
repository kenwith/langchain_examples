"""
Test for the ollama async langgraph agent with structured output example.
"""

import asyncio
import importlib
import sys
from pathlib import Path

import pytest
from pydantic import BaseModel

# Ensure the repository root is on sys.path so the example module can be imported.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def load_example():
    """Import and return the example module."""
    module_name = "examples.ollama_async_langgraph_agent_with_structured_output"
    return importlib.import_module(module_name)


async def _run_example(module):
    """Execute the example's main async entry point and return its result."""
    # Prefer a `main` function; fall back to `run`.
    if hasattr(module, "main"):
        return await module.main()
    if hasattr(module, "run"):
        return await module.run()
    raise AttributeError("Example module must define an async 'main' or 'run' function.")


def test_example_runs_and_returns_structured_output():
    """Verify the example runs and the output is a parsed Pydantic model."""
    module = load_example()
    result = asyncio.run(_run_example(module))

    # The structured output should be a Pydantic model.
    assert isinstance(result, BaseModel), (
        f"Expected the example to return a Pydantic model, got {type(result)}."
    )
    # Optionally, verify that the model contains the expected fields.
    # (This depends on the exact schema defined in the example; adjust as needed.)
    # For now, just check that it has a `dict()` method.
    assert hasattr(result, "dict"), "Result must be a Pydantic model with a dict() method."


if __name__ == "__main__":
    # Minimal demo block to run the test directly.
    pytest.main([__file__])
