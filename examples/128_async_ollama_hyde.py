"""
Async Ollama HyDE example

This example demonstrates how to use the `init_chat_model` function with the
`ollama` provider to generate a hypothetical document (HyDE) for a given
question and then use that document to retrieve relevant context from a
vector store. The entire process is performed asynchronously.

Requirements:
- Ollama running locally with models pulled (e.g., llama3, nomic-embed-text).
- Install `langchain`, `langchain-community`, `faiss-cpu`, and `ollama`.
"""

# 128. Async Ollama HyDE

import asyncio
import os

from langchain.chat_models import init_chat_model
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document


async def generate_hypothetical_document(question: str, chat_model) -> str:
    """Generate a hypothetical document that would answer the given question."""
    prompt = f"""
    Write a concise, factual paragraph that answers the following question.
    The paragraph should be written as if it were a snippet from a textbook.
    Question: {question}
    """
    response = await chat_model.ainvoke(prompt)
    return response.content


async def retrieve(query: str, vectorstore: FAISS, embeddings: OllamaEmbeddings) -> list[Document]:
    """Embed the query and return the most similar documents from the vector store."""
    query_embedding = await embeddings.aembed_query(query)
    return vectorstore.similarity_search_by_vector(query_embedding, k=2)


async def main() -> None:
    # Initialize the chat model with the ollama provider.
    chat_model = init_chat_model(model="llama3", provider="ollama")

    # Initialize embeddings using a dedicated embedding model.
    embeddings = OllamaEmbeddings(model="nomic-embed-text")

    # Create a small sample corpus.
    documents = [
        Document(page_content="The Great Barrier Reef is the world's largest coral reef system, located in the Coral Sea, off the coast of Queensland, Australia."),
        Document(page_content="Photosynthesis is the process by which green plants and some other organisms use sunlight to synthesize foods with the help of chlorophyll."),
        Document(page_content="The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars in Paris, France, named after the engineer Gustave Eiffel."),
    ]

    # Build the vector store (synchronous call is fine here).
    vectorstore = await FAISS.afrom_documents(documents, embeddings)

    # Ask a question.
    question = "What is the Great Barrier Reef?"

    # Generate a hypothetical document using HyDE.
    hypothetical_doc = await generate_hypothetical_document(question, chat_model)
    print("Hypothetical document generated:")
    print(hypothetical_doc)
    print()

    # Use the hypothetical document for retrieval.
    retrieved_docs = await retrieve(hypothetical_doc, vectorstore, embeddings)
    print("Retrieved documents:")
    for i, doc in enumerate(retrieved_docs, 1):
        print(f"{i}. {doc.page_content}")
        print()


if __name__ == "__main__":
    asyncio.run(main())
