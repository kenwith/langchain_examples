"""Tests for the async Ollama prebuilt agent example."""

import asyncio
import importlib.util
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_example():
    """Load the example module from the examples directory."""
    examples_dir = Path(__file__).resolve().parents[1] / "examples"
    example_path = examples_dir / "131_ollama_async_prebuilt_agent.py"
    spec = importlib.util.spec_from_file_location(
        "ollama_async_prebuilt_agent", example_path
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

# ---------------------------------------------------------------------------
# Test: Agent creation uses init_chat_model
# ---------------------------------------------------------------------------

def test_agent_creation_uses_init_chat_model():
    """The example creates the model with init_chat_model and provider 'ollama'."""
    example = load_example()
    model = MagicMock()
    agent = MagicMock()
    agent.ainvoke = AsyncMock(return_value={"output": "mock response"})

    with patch.object(example, "init_chat_model", return_value=model) as mock_init:
        with patch.object(example, "create_agent", return_value=agent) as mock_create:
            result = asyncio.run(example.main())

    mock_init.assert_called_once()
    first_arg = mock_init.call_args[0][0] if mock_init.call_args[0] else ""
    provider = first_arg.split(":")[0] if ":" in first_arg else first_arg
    assert provider == "ollama"

    mock_create.assert_called_once()
    assert mock_create.call_args[0][0] is model

    assert result == {"output": "mock response"}

# ---------------------------------------------------------------------------
# Test: Agent invocation uses ainvoke with a messages list
# ---------------------------------------------------------------------------

def test_agent_invocation_uses_ainvoke():
    """The example sends the user message through the agent's ainvoke method."""
    example = load_example()
    model = MagicMock()
    agent = MagicMock()
    agent.ainvoke = AsyncMock(return_value={"output": "mock response"})

    with patch.object(example, "init_chat_model", return_value=model):
        with patch.object(example, "create_agent", return_value=agent):
            asyncio.run(example.main())

    agent.ainvoke.assert_awaited_once()
    call_kwargs = agent.ainvoke.await_args.kwargs
    messages = call_kwargs.get("messages")
    assert messages is not None
    assert messages[0]["role"] == "user"
    assert "content" in messages[0]

# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    test_agent_creation_uses_init_chat_model()
    test_agent_invocation_uses_ainvoke()
    print("All tests passed.")
