"""
Example 104: Async Custom Retriever with init_chat_model
========================================================

This example demonstrates an asynchronous custom retriever used in a RAG chain.
The chain uses init_chat_model for provider-agnostic model initialization.

## Overview

| Component        | Description                                     |
|------------------|-------------------------------------------------|
| Custom retriever | Implements sync and async relevance search      |
| init_chat_model  | Creates a chat model without provider lock-in   |
| RAG chain        | Combines retriever, prompt, model, and parser   |

## Setup

Set the following environment variables:

- `CHAT_MODEL` - Chat model name (default: `gpt-4o-mini`)
- `CHAT_MODEL_PROVIDER` - Optional model provider name

## Usage

The module can be run directly to invoke the RAG chain with a sample question.
"""

import asyncio
import os
from typing import List

from langchain.chat_models import init_chat_model
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnablePassthrough


class InMemoryRetriever(BaseRetriever):
    """A simple async-capable retriever backed by an in-memory list of documents."""

    documents: List[Document]

    def _get_relevant_documents(self, query: str) -> List[Document]:
        return [
            doc
            for doc in self.documents
            if query.lower() in doc.page_content.lower()
        ]

    async def _aget_relevant_documents(self, query: str) -> List[Document]:
        await asyncio.sleep(0.1)  # Simulate async retrieval work
        return self._get_relevant_documents(query)


def build_retriever() -> InMemoryRetriever:
    """Build a retriever with a small set of in-memory documents."""
    documents = [
        Document(
            page_content="LangChain is a framework for developing applications "
            "powered by language models."
        ),
        Document(
            page_content="Custom retrievers can implement both sync and async "
            "retrieval methods."
        ),
        Document(
            page_content="init_chat_model provides provider-agnostic chat model "
            "initialization."
        ),
    ]
    return InMemoryRetriever(documents=documents)


def build_chain():
    """Build a RAG chain using the async custom retriever and init_chat_model."""
    retriever = build_retriever()
    model = init_chat_model(
        model=os.getenv("CHAT_MODEL", "gpt-4o-mini"),
        model_provider=os.getenv("CHAT_MODEL_PROVIDER"),
    )
    prompt = ChatPromptTemplate.from_template(
        "Answer the question using only the context below.\n\n"
        "Context:\n{context}\n\n"
        "Question:\n{question}"
    )
    chain = (
        {"context": retriever, "question": RunnablePassthrough()}
        | prompt
        | model
        | StrOutputParser()
    )
    return chain


async def main() -> None:
    """Run the RAG chain asynchronously with a sample question."""
    chain = build_chain()
    question = "What does init_chat_model do?"
    answer = await chain.ainvoke(question)
    print(f"Question: {question}")
    print(f"Answer: {answer}")


if __name__ == "__main__":
    asyncio.run(main())
