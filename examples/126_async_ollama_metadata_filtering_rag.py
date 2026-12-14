"""
Async Ollama RAG Example with Metadata Filtering

This example demonstrates how to build a retrieval-augmented generation (RAG)
pipeline using Ollama as the chat model and embeddings provider, with an
asynchronous Chroma vector store. The key feature is filtering documents by
metadata before retrieval, allowing the retriever to return only relevant
chunks based on metadata criteria such as category or source.

The example uses provider-agnostic `init_chat_model` for the LLM and
`OllamaEmbeddings` for embeddings. All operations are asynchronous, leveraging
`asyncio` to handle concurrent tasks. The vector store is Chroma, which
supports async operations natively.

The workflow:
1. Create a set of sample documents with metadata.
2. Add them to a Chroma vector store.
3. Set up a retriever with a metadata filter.
4. Perform a RAG query using the filtered retriever.
5. Print the answer and the retrieved sources.

Run the example with:
    python examples/126_async_ollama_metadata_filtering_rag.py

Ensure Ollama is running locally with the required models (e.g., llama3.1).
"""

import asyncio
import os

from langchain.chat_models import init_chat_model
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# ---------------------------------------------------------------------------
# 126. Async Ollama Metadata Filtering RAG
# ---------------------------------------------------------------------------
# This example shows how to filter documents by metadata before retrieval
# in an async RAG pipeline using Ollama and Chroma.
