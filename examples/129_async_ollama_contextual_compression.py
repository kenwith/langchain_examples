"""
Example: Async Ollama Contextual Compression
============================================

This example demonstrates how to use Ollama with `init_chat_model` for
contextual compression of retrieved documents in an async pipeline.
It loads sample text, splits it, stores it in a Chroma vector store,
and then uses a contextual compression retriever that leverages an
Ollama chat model to extract relevant content from the retrieved
documents. The entire workflow is executed asynchronously.

The example follows the repository conventions:
- provider-agnostic `init_chat_model` usage
- plain function definitions
- README-style headers
- a small `__main__` demo block

No external API keys are required; Ollama runs locally. If any
environment variables are needed, they are referenced via `os.getenv`
with placeholder names.

Dependencies:
    langchain
    langchain-community
    langchain-chroma
    langchain-text-splitters
    ollama (local server)
"""

import asyncio
import os
from typing import List

from langchain.chat_models import init_chat_model
from langchain_community.document_loaders import TextLoader
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.retrievers import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import LLMChainExtractor
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

# Ollama model names (placeholder values; override via env if needed)
OLLAMA_CHAT_MODEL = os.getenv("OLLAMA_CHAT_MODEL", "llama3")
OLLAMA_EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")

# Path to a sample text file (adjust as needed)
SAMPLE_TEXT_PATH = os.getenv("SAMPLE_TEXT_PATH", "sample_doc.txt")


# ---------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------

async def load_and_split_documents(file_path: str) -> List[Document]:
    """
    Load a text file and split it into manageable chunks.

    Args:
        file_path: Path to the text file.

    Returns:
        List of document chunks.
    """
    loader = TextLoader(file_path, encoding="utf-8")
    documents = await loader.aload()
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
    )
    return text_splitter.split_documents(documents)


async def create_vectorstore(documents: List[Document]) -> Chroma:
    """
    Create a Chroma vector store from the given documents.

    Args:
        documents: List of document chunks.

    Returns:
        Chroma vector store instance.
    """
    embeddings = OllamaEmbeddings(model=OLLAMA_EMBED_MODEL)
    vectorstore = await Chroma.afrom_documents(
        documents=documents,
        embedding=embeddings,
        persist_directory="./chroma_db",
    )
    return vectorstore


async def build_compression_retriever(vectorstore: Chroma):
    """
    Build a contextual compression retriever using an Ollama chat model.

    Args:
        vectorstore: A vector store with documents.

    Returns:
        A `ContextualCompressionRetriever` instance.
    """
    # Initialize the chat model using init_chat_model (provider-agnostic)
    llm = init_chat_model(
        model=OLLAMA_CHAT_MODEL,
        provider="ollama",
        temperature=0,
    )

    compressor = LLMChainExtractor.from_llm(llm)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
    return ContextualCompressionRetriever(
        base_compressor=compressor,
        base_retriever=retriever,
    )


async def run_query(query: str, retriever: ContextualCompressionRetriever) -> str:
    """
    Execute a query against the compression retriever asynchronously.

    Args:
        query: The user query.
        retriever: The compression retriever.

    Returns:
        The compressed and combined context as a string.
    """
    docs = await retriever.aget_relevant_documents(query)
    # Combine the compressed documents into a single context string
    context = "\n\n".join(doc.page_content for doc in docs)
    return context


# ---------------------------------------------------------------------
# Main demo
# ---------------------------------------------------------------------

async def main() -> None:
    """
    Main asynchronous demo: load, split, embed, retrieve, and compress.
    """
    print("=== Async Ollama Contextual Compression Demo ===")

    # Load and split documents
    documents = await load_and_split_documents(SAMPLE_TEXT_PATH)
    print(f"Loaded {len(documents)} document chunks.")

    # Create vector store (this may take a moment)
    vectorstore = await create_vectorstore(documents)
    print("Vector store created.")

    # Build compression retriever
    retriever = await build_compression_retriever(vectorstore)
    print("Compression retriever built.")

    # Example query
    query = "What is Ollama and how does it work?"
    print(f"\nQuery: {query}")

    # Retrieve and compress
    context = await run_query(query, retriever)
    print("\n--- Compressed Context ---")
    print(context)

    # Optional: show the retrieved documents before compression
    # raw_docs = await vectorstore.as_retriever().aget_relevant_documents(query)
    # print("\n--- Raw Retrieved Documents ---")
    # for doc in raw_docs:
    #     print(doc.page_content[:200])


if __name__ == "__main__":
    # Ensure the sample file exists (create a dummy if missing)
    if not os.path.exists(SAMPLE_TEXT_PATH):
        with open(SAMPLE_TEXT_PATH, "w", encoding="utf-8") as f:
            f.write(
                "Ollama is a tool for running large language models locally. "
                "It provides a simple API for inference and supports many models. "
                "Ollama is designed for ease of use and privacy, as it runs on "
                "your own hardware. It can be used with LangChain for various tasks."
            )
        print(f"Created sample file: {SAMPLE_TEXT_PATH}")

    asyncio.run(main())
