"""Tests for the Ollama async batch inference example.

| Test | Description |
|------|-------------|
| test_example_syntax | Validates the example file parses and uses the expected API. |
| test_batch_output_structure | Validates the example prints the content of each batch response. |
"""

import ast
import asyncio
import importlib.util
from pathlib import Path
from unittest.mock import patch

from langchain_core.messages import AIMessage

EXAMPLE_PATH = Path(__file__).resolve().parent.parent / "examples" / "ollama_async_batch_inference.py"


def load_example_module():
    """Load the example module from the examples directory."""
    spec = importlib.util.spec_from_file_location("ollama_async_batch_inference", EXAMPLE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_example_syntax():
    """Validate that the example file has valid Python syntax and uses the expected API."""
    assert EXAMPLE_PATH.exists(), f"Example file not found: {EXAMPLE_PATH}"
    source = EXAMPLE_PATH.read_text(encoding="utf-8")
    ast.parse(source)
    assert "init_chat_model" in source, "Example must use init_chat_model"
    assert "abatch" in source, "Example must use abatch for batch inference"


def test_batch_output_structure():
    """Validate that the example prints the content of each batch response."""
    module = load_example_module()
    assert hasattr(module, "main"), "Example must define an async main() function"

    class FakeModel:
        """Minimal stand-in for a chat model with an async batch method."""

        async def abatch(self, prompts):
            return [
                AIMessage(content="First response"),
                AIMessage(content="Second response"),
            ]

    captured = []
    with patch("langchain.chat_models.init_chat_model", return_value=FakeModel()), \
         patch("builtins.print", side_effect=lambda *args: captured.append(" ".join(str(a) for a in args))):
        asyncio.run(module.main())

    assert len(captured) == 2, f"Expected 2 printed responses, got {len(captured)}"
    assert "First response" in captured[0], f"Unexpected first response: {captured[0]}"
    assert "Second response" in captured[1], f"Unexpected second response: {captured[1]}"


if __name__ == "__main__":
    test_example_syntax()
    test_batch_output_structure()
    print("All tests passed.")
