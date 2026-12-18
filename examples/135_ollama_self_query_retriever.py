"""
# 135_ollama_self_query_retriever.py

| #   | Example                           | Description                                                             |
|-----|-----------------------------------|-------------------------------------------------------------------------|
| 135 | ollama_self_query_retriever.py    | Uses Ollama embeddings and a self-querying retriever to apply metadata  |
|     |                                   | filters from natural language questions.                                |

This example demonstrates how to combine Ollama embeddings with a
self-querying retriever. The retriever uses an LLM to translate a natural
language question into a structured query that includes metadata filters.
The resulting filters are applied to the vector store before similarity
search is performed.

Dependencies:
- langchain
- langchain-community
- langchain-ollama
- faiss-cpu
"""

import os

from langchain.chains.query_constructor.base import AttributeInfo
from langchain.chat_models import init_chat_model
from langchain.retrievers.self_query.base import SelfQueryRetriever
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings


def create_movie_documents() -> list[Document]:
    """Create a small set of movie documents with metadata."""
    return [
        Document(
            page_content="A group of astronauts travel through a wormhole to find a new home for humanity.",
            metadata={"genre": "sci-fi", "year": 2014, "rating": 8.6},
        ),
        Document(
            page_content="A young wizard discovers his magical heritage and attends a school of magic.",
            metadata={"genre": "fantasy", "year": 2001, "rating": 7.6},
        ),
        Document(
            page_content="A computer hacker discovers that the world is a simulation and joins a rebellion.",
            metadata={"genre": "sci-fi", "year": 1999, "rating": 8.7},
        ),
        Document(
            page_content="A mobster's therapist tries to help him become a better person.",
            metadata={"genre": "comedy", "year": 1999, "rating": 8.2},
        ),
        Document(
            page_content="A group of toys come to life when humans are not around.",
            metadata={"genre": "animation", "year": 1995, "rating": 8.3},
        ),
        Document(
            page_content="A brilliant mathematician with schizophrenia struggles with his condition.",
            metadata={"genre": "drama", "year": 2001, "rating": 8.2},
        ),
    ]


def create_vectorstore(documents: list[Document]) -> FAISS:
    """Create and return an in-memory FAISS vector store."""
    embeddings = OllamaEmbeddings(
        model="nomic-embed-text",
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
    )
    return FAISS.from_documents(documents, embeddings)


def create_retriever(vectorstore: FAISS) -> SelfQueryRetriever:
    """Create and return a self-querying retriever."""
    llm = init_chat_model(
        os.getenv("CHAT_MODEL", "ollama:llama3.1"),
        temperature=0,
    )

    metadata_field_info = [
        AttributeInfo(
            name="genre",
            description="The genre of the movie",
            type="string",
        ),
        AttributeInfo(
            name="year",
            description="The release year of the movie",
            type="integer",
        ),
        AttributeInfo(
            name="rating",
            description="The average rating of the movie",
            type="float",
        ),
    ]

    document_contents = "A short description of a movie"

    return SelfQueryRetriever.from_llm(
        llm=llm,
        vectorstore=vectorstore,
        document_contents=document_contents,
        metadata_field_info=metadata_field_info,
        enable_limit=True,
        verbose=True,
    )


def run_demo() -> None:
    """Run a demonstration of the self-querying retriever."""
    documents = create_movie_documents()
    vectorstore = create_vectorstore(documents)
    retriever = create_retriever(vectorstore)

    queries = [
        "Find me a science fiction movie from the 1990s",
        "Show me a movie with a rating higher than 8.5",
        "I want a comedy movie released after 2000",
    ]

    for query in queries:
        print(f"\nQuery: {query}")
        print("=" * 60)
        results = retriever.invoke(query)
        for doc in results:
            print(f"- {doc.page_content} (metadata: {doc.metadata})")


if __name__ == "__main__":
    run_demo()
