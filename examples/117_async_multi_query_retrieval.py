"""Async multi-query retrieval example using init_chat_model and async functions.

This example demonstrates how to use the init_chat_model utility to create a
provider-agnostic chat model, and then use it in an async multi-query retrieval
pipeline. The pipeline generates multiple variations of a user question,
retrieves documents for each variation from a vector store, combines and
deduplicates the results, and finally uses the chat model to answer the
original question based on the retrieved context.
"""

import asyncio
import os
from typing import List

from langchain.chat_models import init_chat_model
from langchain.embeddings import OpenAIEmbeddings
from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import FAISS

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
MODEL_NAME = os.getenv("MODEL_NAME", "gpt-4")
MODEL_PROVIDER = os.getenv("MODEL_PROVIDER", "openai")
TEMPERATURE = 0.0
NUM_QUERIES = 3
RETRIEVAL_K = 3

# Sample documents for the example (in a real scenario these would be loaded
# from an external source).
DOCUMENTS = [
    "LangChain is a framework for developing applications powered by language models.",
    "It provides modules for model I/O, retrieval, chains, memory, and agents.",
    "The retrieval module includes document loaders, text splitters, vector stores, and retrievers.",
    "Multi-query retrieval generates several variations of a question to improve recall.",
    "Async support in LangChain allows concurrent execution of I/O-bound operations.",
    "The init_chat_model function creates a chat model instance from a provider name.",
]

# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------
def create_vectorstore(docs: List[str]) -> FAISS:
    """Create a FAISS vector store from a list of documents."""
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    split_docs = text_splitter.split_documents(
        [Document(page_content=doc) for doc in docs]
    )
    embeddings = OpenAIEmbeddings()
    return FAISS.from_documents(split_docs, embeddings)


async def generate_queries(
    question: str, model, num_queries: int = NUM_QUERIES
) -> List[str]:
    """Generate multiple variations of a question using a chat model."""
    prompt = (
        f"Generate {num_queries} different versions of the following question "
        f"to improve retrieval from a vector store. Return each version on a "
        f"new line, without numbering.\n\nQuestion: {question}"
    )
    response = await model.ainvoke(prompt)
    queries = [line.strip() for line in response.content.splitlines() if line.strip()]
    # Ensure we always include the original question
    queries = [question] + queries[: num_queries - 1]
    return queries


async def retrieve_docs(
    queries: List[str], vectorstore: FAISS, k: int = RETRIEVAL_K
) -> List[Document]:
    """Retrieve documents for each query and combine/deduplicate results."""
    async def _retrieve(query: str) -> List[Document]:
        return await vectorstore.asimilarity_search(query, k=k)

    results = await asyncio.gather(*[_retrieve(q) for q in queries])
    # Flatten and deduplicate by page content
    seen = set()
    unique_docs = []
    for docs in results:
        for doc in docs:
            if doc.page_content not in seen:
                seen.add(doc.page_content)
                unique_docs.append(doc)
    return unique_docs


async def multi_query_retrieval(
    question: str, model, vectorstore: FAISS
) -> str:
    """Run the full multi-query retrieval pipeline and return an answer."""
    # Generate query variations
    queries = await generate_queries(question, model)
    print(f"Generated queries: {queries}")

    # Retrieve documents for each query
    docs = await retrieve_docs(queries, vectorstore)
    print(f"Retrieved {len(docs)} unique documents.")

    # Build context and answer
    context = "\n\n".join(doc.page_content for doc in docs)
    prompt = (
        f"Answer the question based on the following context:\n\n"
        f"Context:\n{context}\n\nQuestion: {question}"
    )
    response = await model.ainvoke(prompt)
    return response.content


# ---------------------------------------------------------------------------
# Main demo
# ---------------------------------------------------------------------------
async def main() -> None:
    """Run the async multi-query retrieval example."""
    # Initialize the chat model (provider-agnostic)
    model = init_chat_model(
        model=MODEL_NAME,
        model_provider=MODEL_PROVIDER,
        temperature=TEMPERATURE,
    )

    # Create a vector store from sample documents
    vectorstore = create_vectorstore(DOCUMENTS)

    # Example question
    question = "What is multi-query retrieval and how does async help?"

    # Run the pipeline
    answer = await multi_query_retrieval(question, model, vectorstore)
    print("\nFinal Answer:")
    print(answer)


if __name__ == "__main__":
    asyncio.run(main())
