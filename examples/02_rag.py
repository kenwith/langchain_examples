"""Retrieval-augmented generation (RAG) example using LangChain.

This module demonstrates a basic RAG pipeline:
1. Load documents from a URL or local file.
2. Split documents into chunks.
3. Create embeddings and store them in a vector store.
4. Retrieve relevant chunks for a query.
5. Generate an answer using an LLM.
6. Format and display the retrieved source documents.

The code is structured with reusable helpers for loading documents,
creating a vector store, answering questions, and formatting retrieved
documents, along with clear error messages for missing environment
variables and missing files.

Usage notes:
- To run this example, an OpenAI API key must be set via the
  OPENAI_API_KEY environment variable.
- The default source is a Wikipedia article about LangChain; this can
  be changed by modifying the ``source`` variable in ``main()``.
- The query can also be customized in ``main()``.
- The script accepts either a web URL (http/https) or a local file
  path as the source. If a file path is provided, it must exist.
- The example uses FAISS as the vector store, OpenAI embeddings, and
  a ChatOpenAI model for generation. These dependencies must be
  installed and configured as described in the project documentation.
"""

import os

from langchain.chains import RetrievalQA
from langchain_community.document_loaders import WebBaseLoader, TextLoader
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


def load_documents(source: str) -> list:
    """Load documents from a URL or a local file.

    Args:
        source: A web page URL (starting with http:// or https://) or a
            path to a local file.

    Returns:
        A list of loaded Document objects.

    Raises:
        ValueError: If the source is empty or no content is loaded.
        FileNotFoundError: If the source is a local file path that does
            not exist.
    """
    if not source:
        raise ValueError("A source URL or file path must be provided.")

    # Detect whether the source is a URL or a local file path.
    if source.startswith(("http://", "https://")):
        # WebBaseLoader fetches the page and extracts the main text content.
        loader = WebBaseLoader(source)
    else:
        # For local files, verify the file exists before loading.
        if not os.path.exists(source):
            raise FileNotFoundError(f"File not found: {source}")
        # TextLoader reads the file and creates a Document with its content.
        loader = TextLoader(source, encoding="utf-8")

    documents = loader.load()

    if not documents:
        raise ValueError(f"No content found at source: {source}")
    return documents


def create_vectorstore(chunks: list, openai_api_key: str) -> FAISS:
    """Create and return a FAISS vector store from document chunks.

    Args:
        chunks: A list of Document chunks to embed.
        openai_api_key: OpenAI API key used for embeddings.

    Returns:
        A FAISS vector store containing the embedded chunks.
    """
    embeddings = OpenAIEmbeddings(openai_api_key=openai_api_key)
    return FAISS.from_documents(chunks, embeddings)


def answer_question(vectorstore: FAISS, query: str, openai_api_key: str) -> dict:
    """Answer a query using retrieval-augmented generation.

    Args:
        vectorstore: A vector store to retrieve relevant documents from.
        query: The user question to answer.
        openai_api_key: OpenAI API key used for the language model.

    Returns:
        A dictionary containing the generated answer under the key "result"
        and the retrieved source documents under the key "source_documents".
    """
    llm = ChatOpenAI(openai_api_key=openai_api_key, temperature=0)
    # The retrieval chain first finds the most relevant chunks from the
    # vector store based on semantic similarity to the query, then passes
    # those chunks as context to the LLM to generate a grounded answer.
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=vectorstore.as_retriever(),
        return_source_documents=True,
    )
    return qa_chain.invoke({"query": query})


def format_docs(documents: list) -> str:
    """Format a list of documents into a single readable string.

    Args:
        documents: A list of Document objects with page_content.

    Returns:
        A single string with each document numbered and separated by a divider.
    """
    formatted_parts = []
    for index, document in enumerate(documents, start=1):
        formatted_parts.append(f"Document {index}:\n{document.page_content}")
    return "\n\n---\n\n".join(formatted_parts)


def main() -> None:
    """Run the RAG example."""
    # Check required environment variables upfront for clear errors.
    openai_api_key = get_required_env("OPENAI_API_KEY")

    # Configuration: can be a URL or a local file path.
    source = "https://en.wikipedia.org/wiki/LangChain"
    query = "What is the main topic of the documents?"

    # 1. Load documents from the source (URL or local file).
    print("Loading documents from source...")
    documents = load_documents(source)

    # 2. Split documents into smaller chunks for embedding and retrieval.
    #    Chunking helps the retriever find precise sections that are
    #    semantically relevant to the query.
    print("Splitting documents...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
    )
    chunks = text_splitter.split_documents(documents)

    # 3. Create embeddings and vector store.
    #    Each chunk is converted into a vector representation, and these
    #    vectors are stored in a FAISS index for fast similarity search.
    print("Creating embeddings and vector store...")
    vectorstore = create_vectorstore(chunks, openai_api_key)

    # 4. Answer the question using the retrieval chain.
    #    The retriever selects the most relevant chunks from the vector
    #    store, and the LLM uses those chunks as context to answer the
    #    query. This grounds the answer in the loaded documents.
    print(f"Query: {query}")
    response = answer_question(vectorstore, query, openai_api_key)
    print(f"Answer: {response['result']}")

    # 5. Format and display the retrieved source documents.
    #    These are the exact chunks that were used as context for the
    #    generated answer, providing transparency and verifiability.
    print("Retrieved documents:")
    print(format_docs(response["source_documents"]))


if __name__ == "__main__":
    main()
