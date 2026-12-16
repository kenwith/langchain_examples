"""Retrieval-augmented generation (RAG) example using LangChain.

This module demonstrates a basic RAG pipeline:
1. Load documents from a directory.
2. Split documents into chunks.
3. Create embeddings and store them in a vector store.
4. Retrieve relevant chunks for a query.
5. Generate an answer using an LLM.

The code is structured with a reusable document loading helper and clear error
messages for missing environment variables.
"""

import os
from pathlib import Path

from langchain.chains import RetrievalQA
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain.text_splitter import RecursiveCharacterTextSplitter


def get_required_env(var_name: str) -> str:
    """Return the value of an environment variable or raise a clear error."""
    value = os.getenv(var_name)
    if not value:
        raise EnvironmentError(
            f"Missing required environment variable: {var_name}. "
            f"Please set it in your environment or .env file."
        )
    return value


def load_documents(data_dir: str) -> list:
    """Load documents from a directory using a reusable helper.

    Args:
        data_dir: Path to the directory containing text files.

    Returns:
        A list of loaded Document objects.
    """
    if not Path(data_dir).exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    loader = DirectoryLoader(
        data_dir,
        glob="**/*.txt",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
    )
    documents = loader.load()
    if not documents:
        raise ValueError(f"No text documents found in directory: {data_dir}")
    return documents


def main() -> None:
    """Run the RAG example."""
    # Check required environment variables upfront for clear errors.
    openai_api_key = get_required_env("OPENAI_API_KEY")

    # Configuration
    data_dir = "data"
    query = "What is the main topic of the documents?"

    # 1. Load documents
    print("Loading documents...")
    documents = load_documents(data_dir)

    # 2. Split documents
    print("Splitting documents...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
    )
    chunks = text_splitter.split_documents(documents)

    # 3. Create embeddings and vector store
    print("Creating embeddings and vector store...")
    embeddings = OpenAIEmbeddings(openai_api_key=openai_api_key)
    vectorstore = FAISS.from_documents(chunks, embeddings)

    # 4. Create retrieval QA chain
    print("Setting up retrieval chain...")
    llm = ChatOpenAI(openai_api_key=openai_api_key, temperature=0)
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=vectorstore.as_retriever(),
    )

    # 5. Ask a question
    print(f"Query: {query}")
    response = qa_chain.invoke({"query": query})
    print(f"Answer: {response['result']}")


if __name__ == "__main__":
    main()
