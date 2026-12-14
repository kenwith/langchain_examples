"""
Async Ollama RAG Example with Query Rewriting
=============================================

This example demonstrates an asynchronous Retrieval-Augmented Generation (RAG) pipeline
using Ollama for embeddings and chat, with a query rewriting step that improves retrieval
quality. The user query is first rewritten by an LLM to generate a more effective search
query, which is then used to retrieve relevant document chunks from a vector store.
Finally, the original question is answered using the retrieved context.

The example uses provider-agnostic `init_chat_model` to create the chat model and
`OllamaEmbeddings` for document embeddings. It is designed to be run as a standalone script
with a small demo at the end.
"""

import asyncio
import os
from typing import List

from langchain.chat_models import init_chat_model
from langchain_community.document_loaders import TextLoader
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

# -------------------------------------------------------------------------------------
# Configuration
# -------------------------------------------------------------------------------------
# Model names can be overridden via environment variables.
# OLLAMA_BASE_URL should point to the Ollama server (default is http://localhost:11434)
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
CHAT_MODEL = os.getenv("CHAT_MODEL", "llama3")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")

# -------------------------------------------------------------------------------------
# Document Preparation
# -------------------------------------------------------------------------------------
async def load_and_split_document(file_path: str) -> List[Document]:
    """Load a text file and split it into chunks."""
    loader = TextLoader(file_path, encoding="utf-8")
    documents = await loader.aload()
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
    )
    return text_splitter.split_documents(documents)


async def create_vectorstore(documents: List[Document]) -> FAISS:
    """Create a FAISS vector store from documents using Ollama embeddings."""
    embeddings = OllamaEmbeddings(
        model=EMBED_MODEL,
        base_url=OLLAMA_BASE_URL,
    )
    # FAISS.from_documents is synchronous; wrap in a thread to avoid blocking
    loop = asyncio.get_event_loop()
    vectorstore = await loop.run_in_executor(
        None, FAISS.from_documents, documents, embeddings
    )
    return vectorstore

# -------------------------------------------------------------------------------------
# Query Rewriting
# -------------------------------------------------------------------------------------
async def rewrite_query(query: str) -> str:
    """
    Rewrite a user query to be more effective for retrieval.
    Uses the chat model to generate a search-oriented query.
    """
    chat_model = init_chat_model(
        model=CHAT_MODEL,
        provider="ollama",
        base_url=OLLAMA_BASE_URL,
    )
    messages = [
        (
            "system",
            "You are an expert at reformulating user questions into concise, "
            "search-friendly queries for a retrieval system. Do not answer the "
            "question, only produce the rewritten query.",
        ),
        ("human", f"Rewrite this question: {query}"),
    ]
    response = await chat_model.ainvoke(messages)
    rewritten = response.content.strip()
    return rewritten

# -------------------------------------------------------------------------------------
# Retrieval
# -------------------------------------------------------------------------------------
async def retrieve_documents(query: str, vectorstore: FAISS, k: int = 3) -> List[Document]:
    """Retrieve the top k documents relevant to the query."""
    # FAISS similarity search is synchronous; run in executor
    loop = asyncio.get_event_loop()
    docs = await loop.run_in_executor(
        None, vectorstore.similarity_search, query, k
    )
    return docs

# -------------------------------------------------------------------------------------
# Answer Generation
# -------------------------------------------------------------------------------------
async def generate_answer(question: str, context: List[Document]) -> str:
    """
    Generate an answer based on the original question and retrieved context.
    """
    chat_model = init_chat_model(
        model=CHAT_MODEL,
        provider="ollama",
        base_url=OLLAMA_BASE_URL,
    )
    context_text = "\n\n".join([doc.page_content for doc in context])
    messages = [
        (
            "system",
            "You are a helpful assistant. Use the provided context to answer the "
            "user's question. If the context does not contain the answer, say so.",
        ),
        (
            "human",
            f"Context:\n{context_text}\n\nQuestion: {question}\n\nAnswer:",
        ),
    ]
    response = await chat_model.ainvoke(messages)
    return response.content

# -------------------------------------------------------------------------------------
# Main Pipeline
# -------------------------------------------------------------------------------------
async def run_rag_pipeline(question: str, document_path: str) -> str:
    """Orchestrate the full RAG pipeline."""
    # 1. Load and split the document
    documents = await load_and_split_document(document_path)
    # 2. Create vector store
    vectorstore = await create_vectorstore(documents)
    # 3. Rewrite the query
    rewritten_query = await rewrite_query(question)
    print(f"Rewritten query: {rewritten_query}")
    # 4. Retrieve relevant documents using the rewritten query
    retrieved_docs = await retrieve_documents(rewritten_query, vectorstore)
    # 5. Generate answer using the original question and retrieved context
    answer = await generate_answer(question, retrieved_docs)
    return answer

# -------------------------------------------------------------------------------------
# Demo
# -------------------------------------------------------------------------------------
if __name__ == "__main__":
    # Example question and document path (adjust as needed)
    demo_question = "What are the main components of a RAG system?"
    demo_document = "path/to/your/document.txt"  # Replace with an actual file path

    if not os.path.exists(demo_document):
        print(f"Error: Document file '{demo_document}' not found.")
        print("Please provide a valid text file path.")
        exit(1)

    answer = asyncio.run(run_rag_pipeline(demo_question, demo_document))
    print("\nFinal Answer:")
    print(answer)
