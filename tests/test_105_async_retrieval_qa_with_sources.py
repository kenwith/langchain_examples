"""Tests for the async retrieval QA with sources example.

| Parameter          | Value                                     |
|--------------------|-------------------------------------------|
| Model              | os.getenv("CHAT_MODEL")                   |
| Provider           | os.getenv("CHAT_PROVIDER")                |
| Retriever          | Any compatible retriever                  |
| Source documents   | Returned in the result under "sources"    |
"""

import asyncio
import os
from unittest.mock import AsyncMock, patch

import pytest
from langchain.chat_models import init_chat_model
from langchain_core.documents import Document
from langchain_core.messages import AIMessage


async def async_retrieval_qa_with_sources(question: str, retriever) -> dict:
    """Run async retrieval QA and return the answer with source documents."""
    llm = init_chat_model(
        model=os.getenv("CHAT_MODEL", "gpt-4"),
        provider=os.getenv("CHAT_PROVIDER"),
    )
    docs = await retriever.ainvoke(question)
    context = "\n\n".join(doc.page_content for doc in docs)
    prompt = (
        f"Answer the question using the context below.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}"
    )
    response = await llm.ainvoke(prompt)
    answer = response.content if hasattr(response, "content") else str(response)
    return {"answer": answer, "sources": docs}


@pytest.mark.asyncio
async def test_async_retrieval_qa_returns_source_documents():
    """Verify that the original source documents are returned in the result."""
    docs = [
        Document(page_content="LangChain is a framework."),
        Document(page_content="It simplifies LLM applications."),
    ]
    retriever = AsyncMock()
    retriever.ainvoke = AsyncMock(return_value=docs)

    mock_llm = AsyncMock()
    mock_llm.ainvoke = AsyncMock(return_value=AIMessage(content="LangChain is a framework."))

    with patch(f"{__name__}.init_chat_model", return_value=mock_llm) as mock_init:
        result = await async_retrieval_qa_with_sources("What is LangChain?", retriever)

    assert result["answer"] == "LangChain is a framework."
    assert result["sources"] == docs
    mock_init.assert_called_once_with(
        model=os.getenv("CHAT_MODEL", "gpt-4"),
        provider=os.getenv("CHAT_PROVIDER"),
    )


@pytest.mark.asyncio
async def test_async_retrieval_qa_formats_source_documents_in_prompt():
    """Verify that source documents are formatted into the prompt correctly."""
    docs = [
        Document(page_content="First source."),
        Document(page_content="Second source."),
    ]
    retriever = AsyncMock()
    retriever.ainvoke = AsyncMock(return_value=docs)

    mock_llm = AsyncMock()
    mock_llm.ainvoke = AsyncMock(return_value=AIMessage(content="Answer."))

    with patch(f"{__name__}.init_chat_model", return_value=mock_llm):
        await async_retrieval_qa_with_sources("Test question", retriever)

    prompt = mock_llm.ainvoke.await_args.args[0]
    assert "First source.\n\nSecond source." in prompt
    assert "Test question" in prompt


if __name__ == "__main__":
    async def demo():
        retriever = AsyncMock()
        retriever.ainvoke = AsyncMock(
            return_value=[
                Document(page_content="LangChain is a framework for developing LLM applications."),
                Document(page_content="It provides modules for models, prompts, and chains."),
            ]
        )

        mock_llm = AsyncMock()
        mock_llm.ainvoke = AsyncMock(
            return_value=AIMessage(content="LangChain is a framework for developing LLM applications.")
        )

        with patch(f"{__name__}.init_chat_model", return_value=mock_llm):
            result = await async_retrieval_qa_with_sources(
                "What is LangChain?", retriever
            )

        print("Answer:", result["answer"])
        print("Sources:")
        for doc in result["sources"]:
            print(f"- {doc.page_content}")

    asyncio.run(demo())
