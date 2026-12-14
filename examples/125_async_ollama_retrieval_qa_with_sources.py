"""
Example: 125_async_ollama_retrieval_qa_with_sources.py
Description: Demonstrates async retrieval-augmented QA with source citations using Ollama.
Tags: async, ollama, retrieval, qa, sources
"""

import asyncio
import os
from langchain.chat_models import init_chat_model
from langchain_ollama import OllamaEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.docstore.document import Document
from langchain_chroma import Chroma
from langchain.chains import RetrievalQAWithSourcesChain

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
# Ollama base URL can be overridden via environment variable
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "nomic-embed-text")
CHAT_MODEL = os.getenv("CHAT_MODEL", "llama3.1")
TEMPERATURE = 0.0

# Sample documents for the example
SAMPLE_DOCUMENTS = [
    Document(
        page_content="LangChain is a framework for developing applications powered by language models. "
        "It provides standard interfaces for chains, agents, and retrieval strategies."
    ),
    Document(
        page_content="Ollama allows running large language models locally. It supports many models such as "
        "Llama 3, Mistral, and Gemma, and can be used with LangChain via the Ollama integration."
    ),
    Document(
        page_content="Retrieval-augmented generation (RAG) combines a retrieval step with a language model. "
        "It enhances the model's knowledge by fetching relevant documents from a corpus."
    ),
    Document(
        page_content="Async programming in Python enables concurrent execution of I/O-bound tasks. "
        "LangChain provides async methods for chains and retrievers to improve performance."
    ),
    Document(
        page_content="Source citations in RAG systems allow users to verify the information provided by the model. "
        "They typically include the document title, page number, or a direct link."
    ),
]

# ---------------------------------------------------------------------------
# Functions
# ---------------------------------------------------------------------------
def build_vector_store(documents, embedding_model, base_url):
    """Create a Chroma vector store from the given documents."""
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    splits = text_splitter.split_documents(documents)

    embeddings = OllamaEmbeddings(
        model=embedding_model,
        base_url=base_url,
    )

    vectorstore = Chroma.from_documents(
        documents=splits,
        embedding=embeddings,
        persist_directory="./chroma_db_async_ollama",
    )
    return vectorstore

def create_retrieval_qa_chain(llm, retriever):
    """Create a RetrievalQAWithSourcesChain for async usage."""
    return RetrievalQAWithSourcesChain.from_llm(
        llm=llm,
        retriever=retriever,
        return_source_documents=True,
    )

async def ask_question(question, chain):
    """Run the QA chain asynchronously and return the result."""
    result = await chain.arun(question)
    return result

def format_sources(sources):
    """Format a list of sources into a consistent, readable string."""
    if not sources:
        return "No sources found."
    lines = ["- " + source for source in sources]
    return "\n".join(lines)

# ---------------------------------------------------------------------------
# Main demo
# ---------------------------------------------------------------------------
async def main():
    # Initialize the language model (provider-agnostic via init_chat_model)
    llm = init_chat_model(
        model=CHAT_MODEL,
        provider="ollama",
        temperature=TEMPERATURE,
        base_url=OLLAMA_BASE_URL,
    )

    # Build vector store and retriever
    vectorstore = build_vector_store(SAMPLE_DOCUMENTS, EMBEDDING_MODEL, OLLAMA_BASE_URL)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    # Create the QA chain
    chain = create_retrieval_qa_chain(llm, retriever)

    # Example question
    question = "What is retrieval-augmented generation and how does Ollama help?"
    print(f"Question: {question}\n")

    result = await ask_question(question, chain)
    print("Answer:", result["answer"])
    print("\nSources:")
    print(format_sources(result["sources"]))

if __name__ == "__main__":
    asyncio.run(main())
