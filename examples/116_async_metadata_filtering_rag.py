"""
Example: 116 - Async Metadata Filtering RAG

This example demonstrates a Retrieval-Augmented Generation (RAG) pipeline
with metadata filtering, implemented asynchronously. It uses the provider-agnostic
`init_chat_model` function to create a chat model, a local vector store (FAISS)
with fake embeddings for simplicity, and a metadata filter to narrow down the
retrieved context. The entire flow is wrapped in an async `main` function.
"""

import asyncio
import os

from langchain.chat_models import init_chat_model
from langchain_core.documents import Document
from langchain_core.embeddings import FakeEmbeddings
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_community.vectorstores import FAISS

# ---------------------------------------------------------------------------
# Example: Async Metadata Filtering RAG
# ---------------------------------------------------------------------------
# This example shows how to:
# 1. Create a set of documents with metadata.
# 2. Store them in a vector store with embeddings.
# 3. Perform a similarity search with a metadata filter.
# 4. Use a chat model to generate an answer based on the filtered context.
# ---------------------------------------------------------------------------


async def main() -> None:
    """
    Run the async metadata-filtering RAG example.
    """
    # 1. Prepare documents with metadata
    documents = [
        Document(
            page_content="The sky is blue on a clear day.",
            metadata={"topic": "nature", "year": 2020},
        ),
        Document(
            page_content="The ocean is deep and mysterious.",
            metadata={"topic": "nature", "year": 2021},
        ),
        Document(
            page_content="Python is a versatile programming language.",
            metadata={"topic": "technology", "year": 2022},
        ),
        Document(
            page_content="LangChain simplifies building LLM applications.",
            metadata={"topic": "technology", "year": 2023},
        ),
        Document(
            page_content="The stock market can be unpredictable.",
            metadata={"topic": "finance", "year": 2020},
        ),
        Document(
            page_content="Investing early often yields long-term benefits.",
            metadata={"topic": "finance", "year": 2021},
        ),
    ]

    # 2. Create embeddings and vector store
    # Using FakeEmbeddings to avoid external API calls; replace with real embeddings in practice.
    embeddings = FakeEmbeddings(size=128)
    vectorstore = FAISS.from_documents(documents, embeddings)

    # 3. Define a metadata filter (e.g., only documents from 2022 and later)
    metadata_filter = {"year": {"$gte": 2022}}

    # 4. Create a retriever with the filter
    retriever = vectorstore.as_retriever(
        search_kwargs={"k": 2, "filter": metadata_filter}
    )

    # 5. Initialize a chat model (provider-agnostic)
    # Set the environment variable OPENAI_API_KEY or use another provider.
    chat_model = init_chat_model(
        model="gpt-4o-mini",
        model_provider="openai",
        temperature=0,
        api_key=os.getenv("OPENAI_API_KEY"),  # placeholder; never hardcode keys
    )

    # 6. Create a prompt template
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a helpful assistant. Answer the question based only on the provided context.",
            ),
            ("human", "Context: {context}\n\nQuestion: {question}"),
        ]
    )

    # 7. Build the RAG chain
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | chat_model
        | StrOutputParser()
    )

    # 8. Ask a question
    question = "What does LangChain do?"
    print(f"Question: {question}")
    print("Filter: year >= 2022 (only technology and finance 2022+ docs retrieved)")

    # 9. Invoke the chain asynchronously
    answer = await rag_chain.ainvoke(question)
    print(f"Answer: {answer}")


if __name__ == "__main__":
    asyncio.run(main())
