"""RAG with Query Rewriting.

| | |
|---|---|
| Description | Demonstrates a RAG pipeline that rewrites the user query before retrieval. |
| Model | Provider-agnostic `init_chat_model` |
| Retriever | `InMemoryVectorStore` with OpenAI embeddings |
| Credentials | `OPENAI_API_KEY` (or other provider key) |
"""

import os

from langchain.chat_models import init_chat_model
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_openai import OpenAIEmbeddings

SAMPLE_DOCUMENTS = [
    "LangChain is a framework for developing applications powered by language models.",
    "RAG stands for Retrieval-Augmented Generation, combining retrieval of external knowledge with LLM generation.",
    "Query rewriting is a technique used in RAG to reformulate a user query to improve retrieval quality.",
    "Prompt templates in LangChain allow flexible formatting of prompts with variables.",
    "InMemoryVectorStore is a lightweight vector store that stores embeddings in memory.",
]


def load_documents():
    """Create Document objects from sample text."""
    return [Document(page_content=text) for text in SAMPLE_DOCUMENTS]


def build_retriever(documents):
    """Build an in-memory vector store retriever."""
    embeddings = OpenAIEmbeddings()
    vector_store = InMemoryVectorStore.from_documents(documents, embeddings)
    return vector_store.as_retriever(search_kwargs={"k": 2})


def rewrite_query(question, chat_model):
    """Rewrite a user question into a search-friendly query."""
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are an expert at reformulating user questions to improve retrieval. "
                "Rewrite the following question as a clear, standalone, and search-friendly query. "
                "Return only the rewritten query.",
            ),
            ("human", "{question}"),
        ]
    )
    chain = prompt | chat_model | StrOutputParser()
    return chain.invoke({"question": question})


def generate_answer(question, retriever, chat_model):
    """Generate an answer using rewritten query retrieval."""
    rewritten_query = rewrite_query(question, chat_model)
    retrieved_docs = retriever.invoke(rewritten_query)
    context = "\n\n".join(doc.page_content for doc in retrieved_docs)

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Answer the question based only on the provided context.",
            ),
            ("human", "Context:\n{context}\n\nQuestion: {question}"),
        ]
    )
    chain = prompt | chat_model | StrOutputParser()
    return chain.invoke({"context": context, "question": question})


def main():
    """Run the RAG with query rewriting example."""
    chat_model = init_chat_model(model=os.getenv("CHAT_MODEL", "gpt-4o-mini"), temperature=0)
    documents = load_documents()
    retriever = build_retriever(documents)

    question = "What is query rewriting in RAG?"
    answer = generate_answer(question, retriever, chat_model)

    print(f"Question: {question}")
    print(f"Answer: {answer}")


if __name__ == "__main__":
    main()
