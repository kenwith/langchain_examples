"""
Example 138: Async Ollama Reranking
===================================

.. table::
   :widths: auto

   ================  ============================================================
   Field             Value
   ================  ============================================================
   Title             Async Ollama Reranking
   Description       Retrieves documents using vector similarity and reranks them
                     with an Ollama model to improve relevance ordering.
   Provider          Ollama
   Model             llama3 (or any chat model supported by Ollama)
   Embeddings        OllamaEmbeddings
   Vector Store      FAISS
   Async             Yes
   ================  ============================================================
"""

import asyncio
import os

from langchain.chat_models import init_chat_model
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_text_splitters import RecursiveCharacterTextSplitter


def load_and_index_documents() -> FAISS:
    """Load sample documents, split, embed, and index them in a FAISS vector store."""
    # Sample documents (replace with real data as needed)
    sample_texts = [
        "The quick brown fox jumps over the lazy dog. This is a common phrase.",
        "Artificial intelligence is transforming many industries, including healthcare.",
        "Ollama provides local LLM inference with a simple API.",
        "Retrieval augmented generation combines retrieval and generation for better answers.",
        "Vector stores enable efficient similarity search on embeddings.",
        "The weather in San Francisco is often foggy and cool.",
        "Python is a popular programming language for data science and machine learning.",
        "LangChain is a framework for developing applications powered by language models.",
    ]

    documents = [Document(page_content=text) for text in sample_texts]

    # Split documents into chunks (optional for small docs, but done for demonstration)
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=20)
    split_docs = text_splitter.split_documents(documents)

    # Create embeddings using Ollama
    embeddings = OllamaEmbeddings(
        model=os.getenv("OLLAMA_EMBEDDING_MODEL", "llama3"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
    )

    # Index the documents
    vectorstore = FAISS.from_documents(split_docs, embeddings)
    return vectorstore


async def retrieve_documents(vectorstore: FAISS, query: str, k: int = 4) -> list[Document]:
    """Asynchronously retrieve the top k documents similar to the query."""
    # FAISS retrieval is synchronous; we wrap it in an async function for interface consistency.
    docs = vectorstore.similarity_search(query, k=k)
    return docs


async def rerank_documents(query: str, documents: list[Document]) -> list[tuple[Document, float]]:
    """
    Rerank documents by relevance to the query using an Ollama chat model.
    Returns a list of (document, score) tuples sorted by score descending.
    """
    # Initialize the chat model (provider-agnostic)
    model = init_chat_model(
        model=os.getenv("OLLAMA_CHAT_MODEL", "llama3"),
        model_provider="ollama",
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        temperature=0,
    )

    # Define a prompt to score relevance
    prompt = ChatPromptTemplate.from_template(
        "You are a relevance scorer. Given a query and a document, "
        "output a single number between 1 and 10 indicating how relevant "
        "the document is to the query. Output only the number.\n"
        "Query: {query}\n"
        "Document: {document}\n"
        "Score:"
    )

    chain = prompt | model | StrOutputParser()

    # Score each document concurrently
    async def score_document(doc: Document) -> tuple[Document, float]:
        try:
            result = await chain.ainvoke({"query": query, "document": doc.page_content})
            score = float(result.strip())
        except (ValueError, AttributeError):
            # Fallback to a neutral score if parsing fails
            score = 5.0
        return doc, score

    scored = await asyncio.gather(*(score_document(doc) for doc in documents))

    # Sort by score descending
    reranked = sorted(scored, key=lambda x: x[1], reverse=True)
    return reranked


async def main() -> None:
    """Run the example end-to-end."""
    # Build the vector store
    vectorstore = load_and_index_documents()

    # Define a query
    query = "What is LangChain and how does it use vector stores?"

    # Retrieve initial documents
    retrieved = await retrieve_documents(vectorstore, query, k=4)
    print("Initial retrieved documents (unordered):")
    for i, doc in enumerate(retrieved, 1):
        print(f"{i}. {doc.page_content[:80]}...")

    # Rerank the retrieved documents
    reranked = await rerank_documents(query, retrieved)

    print("\nReranked documents (by relevance):")
    for i, (doc, score) in enumerate(reranked, 1):
        print(f"{i}. [Score: {score:.1f}] {doc.page_content[:80]}...")


if __name__ == "__main__":
    asyncio.run(main())
