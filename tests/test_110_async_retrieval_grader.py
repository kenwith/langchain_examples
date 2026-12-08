"""Tests for the async retrieval grader example.

Test matrix:
| Test case          | Mock response | Expected result |
|--------------------|---------------|-----------------|
| relevant document  | yes           | True            |
| irrelevant document| no            | False           |
"""

import os
from unittest.mock import AsyncMock, patch

import pytest

import async_retrieval_grader


@pytest.mark.asyncio
async def test_grade_document_relevant():
    """Verify that a 'yes' model response results in a True grade."""
    mock_model = AsyncMock()
    mock_model.ainvoke.return_value = "yes"

    with patch.object(async_retrieval_grader, "init_chat_model", return_value=mock_model):
        result = await async_retrieval_grader.grade_document(
            "What is LangChain?", "LangChain is a framework for building applications with LLMs."
        )

    assert result is True
    mock_model.ainvoke.assert_awaited_once()


@pytest.mark.asyncio
async def test_grade_document_not_relevant():
    """Verify that a 'no' model response results in a False grade."""
    mock_model = AsyncMock()
    mock_model.ainvoke.return_value = "no"

    with patch.object(async_retrieval_grader, "init_chat_model", return_value=mock_model):
        result = await async_retrieval_grader.grade_document(
            "What is LangChain?", "The weather today is sunny with a chance of rain."
        )

    assert result is False
    mock_model.ainvoke.assert_awaited_once()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
