"""Async self-querying retriever with Ollama embeddings and chat."""

# 139. Async Ollama Self-Query Retriever
# ======================================
# Description: Use a self-querying retriever asynchronously with Ollama.
# Dependencies: langchain, langchain-ollama, langchain-chroma
# Usage: python examples/139_async_ollama_self_query_retriever.py

import asyncio

from langchain.chat_models import init_chat_model
from langchain.retrievers.self_query import SelfQueryRetriever
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStore


def create_vectorstore() -> VectorStore:
    """Create an in-memory Chroma vector store with sample movie documents."""
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    documents = [
        Document(
            page_content="A group of scientists discover a portal to another dimension.",
            metadata={"year": 1980, "genre": "sci-fi"},
        ),
        Document(
            page_content="A young wizard discovers his magical heritage.",
            metadata={"year": 2001, "genre": "fantasy"},
        ),
        Document(
            page_content="A detective investigates a series of murders in a small town.",
            metadata={"year": 1995, "genre": "crime"},
        ),
        Document(
            page_content="A spaceship crew battles an alien creature.",
            metadata={"year": 1979, "genre": "horror"},
        ),
    ]
    return Chroma.from_documents(documents, embeddings)


def create_retriever(vectorstore: VectorStore) -> SelfQueryRetriever:
    """Create a self-querying retriever using a chat model and vector store."""
    llm = init_chat_model(model="ollama/llama3", temperature=0)
    document_contents = "Movie descriptions"
    metadata_field_info = [
        {"name": "year", "description": "Year the movie was made", "type": "integer"},
        {"name": "genre", "description": "Genre of the movie", "type": "string"},
    ]
    return SelfQueryRetriever.from_llm(
        llm=llm,
        vectorstore=vectorstore,
        document_contents=document_contents,
        metadata_field_info=metadata_field_info,
        enable_limit=True,
    )


async def main() -> None:
    """Run async queries against the self-querying retriever."""
    vectorstore = create_vectorstore()
    retriever = create_retriever(vectorstore)

    queries = [
        "What sci-fi movie was made in 1980?",
        "Show me a fantasy movie from 2001",
    ]
    for query in queries:
        print(f"Query: {query}")
        docs = await retriever.ainvoke(query)
        for doc in docs:
            print(f"  - {doc.page_content} (year={doc.metadata['year']}, genre={doc.metadata['genre']})")


if __name__ == "__main__":
    asyncio.run(main())
