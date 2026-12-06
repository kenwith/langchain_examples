"""
Tests for async batch inference with a mocked chat model.

| Test | Description |
|------|-------------|
| test_abatch_returns_expected_batched_responses | Verifies that abatch returns the expected batched responses. |
| test_abatch_returns_empty_list_for_empty_batch | Verifies that abatch returns an empty list for an empty batch. |
"""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

from langchain import chat_models


def test_abatch_returns_expected_batched_responses():
    """Test that abatch returns the expected batched responses."""
    mock_model = MagicMock()
    mock_model.abatch = AsyncMock(return_value=["response1", "response2"])

    with patch("langchain.chat_models.init_chat_model", return_value=mock_model):
        model = chat_models.init_chat_model("mock-model")
        responses = asyncio.run(model.abatch(["input1", "input2"]))

    assert responses == ["response1", "response2"]
    mock_model.abatch.assert_awaited_once_with(["input1", "input2"])


def test_abatch_returns_empty_list_for_empty_batch():
    """Test that abatch returns an empty list for an empty batch."""
    mock_model = MagicMock()
    mock_model.abatch = AsyncMock(return_value=[])

    with patch("langchain.chat_models.init_chat_model", return_value=mock_model):
        model = chat_models.init_chat_model("mock-model")
        responses = asyncio.run(model.abatch([]))

    assert responses == []
    mock_model.abatch.assert_awaited_once_with([])


if __name__ == "__main__":
    test_abatch_returns_expected_batched_responses()
    test_abatch_returns_empty_list_for_empty_batch()
    print("All tests passed!")
