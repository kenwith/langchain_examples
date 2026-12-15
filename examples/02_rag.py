"""Retrieval-augmented generation (RAG) example using LangChain.

This script builds a Chroma vector store from text files and answers questions
using a chat model with retrieval context. It can be run in two modes:

1. Create/update the vector store:
   python examples/02_rag.py --create [directory_path]

   If directory_path is omitted, the script uses built-in sample texts.

2. Query an existing vector store:
   python examples/02_rag.py

Setup:
- Install the required packages:
  pip install langchain langchain-community langchain-openai chromadb
  Additional provider packages may be required for other chat models.
- The OPENAI_API_KEY environment variable must be set to a valid OpenAI API key for embeddings.
- Optional: Set CHAT_MODEL and CHAT_MODEL_PROVIDER to use a different chat model. Provider-specific API keys may also need to be set.
- Optional: Place text files in a directory to use as the knowledge base.

The script includes several reusable helpers:
- `load_documents` loads documents from a directory or returns built-in sample texts.
- `create_vector_store` creates a vector store from documents and persists it.
- `build_vectorstore` loads documents and creates a vector store, raising an error if no documents are available.
- `load_vector_store` loads an existing vector store from disk.
- `get_or_create_vectorstore` loads an existing vector store if available, otherwise creates one from documents.
- `create_retriever` creates a retriever from a vector store with configurable search options.
- `format_docs` joins the page content of retrieved documents into a single string,
  which is used in the RAG chain to provide context for the chat model.
- `format_sources` formats retrieved documents with their metadata for display,
  used to show the sources alongside the answer.

Retrieval and generation steps:
In query mode, the script performs the following steps to generate an answer:

1. **Retrieval**: A retriever is created from the vector store using the `create_retriever`
   function. This retriever uses a similarity search by default to find the most relevant
   documents for a given question.
2. **Context formatting**: The retrieved documents are passed to `format_docs`, which joins
   their page content into a single context string. This context provides the grounding
   information for the language model.
3. **Prompt construction**: A prompt template is used to combine the context and the user's
   question into a single prompt. The template instructs the model to answer the question
   based only on the provided context.
4. **Generation**: The prompt is sent to a chat model (configured via environment variables
   `CHAT_MODEL` and `CHAT_MODEL_PROVIDER`) through the `init_chat_model` function. The model
   generates an answer, which is then parsed by `StrOutputParser` to produce the final text.
5. **Source display**: After generating the answer, the script retrieves the sources again
   and prints them using `format_sources`, which includes metadata and a snippet of each
   document, allowing the user to verify the answer's provenance.
"""
import argparse
import os
import sys
from collections.abc import Iterable
from typing import Any

from langchain.chat_models import init_chat_model
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_community.embeddings import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnablePassthrough

# Default persist directory for the Chroma vector store.
PERSIST_DIRECTORY = "./chroma_db"

# Sample texts used when no directory is provided.
SAMPLE_TEXTS = [
    "LangChain is a framework for developing applications powered by language models.",
    "Retrieval-augmented generation (RAG) combines a retrieval system with a generative model.",
    "Chroma is a vector database for storing and retrieving embeddings.",
    "The OpenAI API provides access to powerful language models for natural language processing.",
]


def _sample_documents() -> list[Document]:
    """Create a list of sample documents from the built-in texts.

    Returns:
        A list of Document objects created from SAMPLE_TEXTS.
    """
    return [Document(page_content=text) for text in SAMPLE_TEXTS]


def load_documents_from_directory(
    directory_path: str,
    glob_pattern: str = "**/*.txt",
    loader_cls: type[BaseLoader] = TextLoader,
    recursive: bool = True,
    loader_kwargs: dict[str, Any] | None = None,
) -> list[Document]:
    """Load documents from a directory using a specified loader.

    Args:
        directory_path: Path to a directory containing text files.
        glob_pattern: Glob pattern to match files within the directory.
            Defaults to "**/*.txt" to load all text files recursively.
        loader_cls: The loader class to use for each file. Defaults to TextLoader.
        recursive: If True, search subdirectories recursively. Defaults to True.
        loader_kwargs: Additional keyword arguments passed to the loader class.
            For example, for TextLoader you might pass {'encoding': 'utf-8'}.

    Returns:
        A list of Document objects loaded from the matching files.

    Raises:
        FileNotFoundError: If the specified directory does not exist.
    """
    if not os.path.isdir(directory_path):
        raise FileNotFoundError(f"Directory not found: {directory_path}")

    loader = DirectoryLoader(
        directory_path,
        glob=glob_pattern,
        loader_cls=loader_cls,
        recursive=recursive,
        loader_kwargs=loader_kwargs or {},
    )
    return loader.load()


def load_documents(directory_path: str | None) -> list[Document]:
    """Load documents from a directory or return built-in sample texts.

    When a directory is provided, this function uses the default TextLoader with
    UTF-8 encoding and a glob pattern of "**/*.txt" to load all text files recursively.

    Args:
        directory_path: Optional path to a directory containing text files.
            If None, a list of sample documents is returned.

    Returns:
        A list of Document objects loaded from the directory or the built-in samples.

    Raises:
        ValueError: If the directory exists but contains no matching text files.
    """
    if directory_path:
        documents = load_documents_from_directory(
            directory_path,
            glob_pattern="**/*.txt",
            loader_cls=TextLoader,
            loader_kwargs={"encoding": "utf-8"},
        )
        if not documents:
            raise ValueError(f"No documents found in directory: {directory_path}")
        return documents
    return _sample_documents()


def _get_embeddings(embedding: Embeddings | None) -> Embeddings:
    """Return the provided embedding model or a default OpenAI embeddings instance.

    Args:
        embedding: An optional embedding model instance. If None, an
            OpenAIEmbeddings instance is created.

    Returns:
        An Embeddings instance to use for vector store operations.
    """
    return embedding or OpenAIEmbeddings()


def create_vector_store(
    documents: list[Document],
    persist_directory: str | None = PERSIST_DIRECTORY,
    embedding: Embeddings | None = None,
) -> Chroma:
    """Create and persist a Chroma vector store from the given documents.

    Args:
        documents: A list of Document objects to index.
        persist_directory: Directory where the Chroma vector store is persisted.
            If None, the vector store is created in memory and not persisted.
        embedding: An optional embedding model instance. If None, an
            OpenAIEmbeddings instance is used.

    Returns:
        A Chroma vector store containing the embedded documents.

    Raises:
        ValueError: If the documents list is empty.
    """
    if not documents:
        raise ValueError("Cannot create a vector store with no documents.")
    embeddings = _get_embeddings(embedding)
    vectorstore = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        persist_directory=persist_directory,
    )
    return vectorstore


def build_vectorstore(
    directory_path: str | None,
    persist_directory: str | None = PERSIST_DIRECTORY,
    embedding: Embeddings | None = None,
) -> Chroma:
    """Load documents and create a vector store, raising an error if no documents are available.

    Args:
        directory_path: Optional path to a directory containing text files.
            If None, built-in sample texts are used.
        persist_directory: Directory where the Chroma vector store is persisted.
            If None, the vector store is created in memory.
        embedding: An optional embedding model instance. If None, an
            OpenAIEmbeddings instance is used.

    Returns:
        A Chroma vector store containing the embedded documents.

    Raises:
        ValueError: If no documents are found in the directory or sample texts are unavailable.
    """
    documents = load_documents(directory_path)
    return create_vector_store(
        documents,
        persist_directory=persist_directory,
        embedding=embedding,
    )


def load_vector_store(
    persist_directory: str = PERSIST_DIRECTORY,
    embedding: Embeddings | None = None,
) -> Chroma:
    """Load an existing Chroma vector store from disk.

    Args:
        persist_directory: Directory where the Chroma vector store is persisted.
        embedding: An optional embedding model instance. If None, an
            OpenAIEmbeddings instance is used.

    Returns:
        The Chroma vector store loaded from the specified directory.
    """
    embeddings = _get_embeddings(embedding)
    return Chroma(
        persist_directory=persist_directory, embedding_function=embeddings
    )


def get_or_create_vectorstore(
    directory_path: str | None,
    persist_directory: str | None = PERSIST_DIRECTORY,
    embedding: Embeddings | None = None,
) -> Chroma:
    """Load an existing vector store if present, otherwise create it from documents.

    This helper simplifies the workflow: if the persist directory exists and contains
    data, it loads the vector store; otherwise it loads documents (from a directory
    or built-in samples) and creates a new vector store. Errors during loading or
    creation are raised with clear messages.

    Args:
        directory_path: Optional path to a directory containing text files.
            If None, built-in sample texts are used when creating.
        persist_directory: Directory where the Chroma vector store is persisted.
            If None, the vector store is created in memory (no persistence).
        embedding: An optional embedding model instance. If None, an
            OpenAIEmbeddings instance is used.

    Returns:
        A Chroma vector store that is either loaded from disk or newly created.

    Raises:
        ValueError: If no documents are available for creation or the persist
            directory exists but is empty (no vector store data).
    """
    if persist_directory and os.path.isdir(persist_directory):
        # Check if the directory contains any files (Chroma persists data as files)
        if os.listdir(persist_directory):
            try:
                return load_vector_store(persist_directory, embedding)
            except Exception as e:
                raise RuntimeError(
                    f"Failed to load vector store from {persist_directory}: {e}"
                ) from e
        # Directory exists but is empty; treat as non-existent and create below
        # Fall through to creation.

    documents = load_documents(directory_path)
    return create_vector_store(
        documents,
        persist_directory=persist_directory,
        embedding=embedding,
    )


def create_retriever(
    vectorstore: Chroma,
    search_type: str = "similarity",
    search_kwargs: dict[str, Any] | None = None,
) -> BaseRetriever:
    """Create a retriever from a vector store.

    Args:
        vectorstore: A Chroma vector store instance.
        search_type: The type of search to perform, such as "similarity" or "mmr".
            Defaults to "similarity".
        search_kwargs: Additional keyword arguments passed to the search method.
            For example, {"k": 4} to limit the number of results.

    Returns:
        A retriever configured to search the vector store.
    """
    return vectorstore.as_retriever(
        search_type=search_type,
        search_kwargs=search_kwargs or {},
    )


def format_docs(docs: Iterable[Document], separator: str = "\n\n") -> str:
    """Join the content of retrieved documents into a single string.

    Args:
        docs: An iterable of Document objects retrieved from the vector store.
        separator: The string used to separate document contents.

    Returns:
        A single string containing the page content of each document,
        separated by `separator`. If `docs` is empty, returns a fallback
        string indicating that no documents were retrieved.
    """
    documents = list(docs)
    if not documents:
        return "No relevant documents were found."
    return separator.join(doc.page_content for doc in documents)


def format_sources(docs: Iterable[Document], separator: str = "\n\n") -> str:
    """Format retrieved documents with metadata for display.

    Args:
        docs: An iterable of Document objects retrieved from the vector store.
        separator: The string used to separate each document's formatted block.

    Returns:
        A string with each document's metadata and content snippet, separated by `separator`.
    """
    blocks = []
    for i, doc in enumerate(docs, start=1):
        meta = doc.metadata or {}
        # Build a metadata string, skipping empty values
        meta_str = ", ".join(f"{k}: {v}" for k, v in meta.items() if v)
        block = f"Source {i}:\n"
        if meta_str:
            block += f"Metadata: {meta_str}\n"
        # Show a snippet of the content for context
        snippet = doc.page_content[:200] + ("..." if len(doc.page_content) > 200 else "")
        block += f"Content: {snippet}"
        blocks.append(block)
    return separator.join(blocks)


def main() -> None:
    """Run the RAG example in create or query mode."""
    parser = argparse.ArgumentParser(description="RAG example using LangChain.")
    parser.add_argument(
        "--create",
        nargs="?",
        const="",
        metavar="directory_path",
        help="Create or update the vector store from text files in the given directory. "
        "If no directory is provided, built-in sample texts are used.",
    )
    args = parser.parse_args()

    if args.create is not None:
        # Create mode: load documents and build the vector store.
        directory_path = args.create if args.create != "" else None
        try:
            vectorstore = build_vectorstore(
                directory_path,
                persist_directory=PERSIST_DIRECTORY,
            )
        except (FileNotFoundError, ValueError) as e:
            print(f"Error creating vector store: {e}", file=sys.stderr)
            sys.exit(1)
        print(f"Loaded {len(vectorstore._collection.count())} documents.")  # approximate
        print(f"Vector store created/updated at {PERSIST_DIRECTORY}.")
        return

    # Query mode: use the helper to load or create the vector store.
    try:
        vectorstore = get_or_create_vectorstore(
            directory_path=None,
            persist_directory=PERSIST_DIRECTORY,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as e:
        print(f"Error initializing vector store: {e}", file=sys.stderr)
        sys.exit(1)

    retriever = create_retriever(vectorstore)

    # Use init_chat_model to allow provider selection via environment variables.
    chat_model = init_chat_model(
        model=os.getenv("CHAT_MODEL", "gpt-3.5-turbo"),
        model_provider=os.getenv("CHAT_MODEL_PROVIDER") or None,
        temperature=0,
    )

    prompt = PromptTemplate.from_template(
        "Answer the question based only on the following context:\n\n"
        "{context}\n\n"
        "Question: {question}\n"
        "Answer:"
    )
    qa_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | chat_model
        | StrOutputParser()
    )

    print("RAG query mode. Type 'exit' or 'quit' to stop.")
    while True:
        try:
            question = input("\nQuestion: ").strip()
        except EOFError:
            break
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue
        try:
            answer = qa_chain.invoke(question)
            print(f"Answer: {answer}")
        except Exception as e:
            print(f"Error during query: {e}", file=sys.stderr)
            continue

        # Retrieve and display the sources used for the answer
        try:
            sources = retriever.invoke(question)
            if sources:
                print("\nSources:")
                print(format_sources(sources))
        except Exception as e:
            print(f"Error retrieving sources: {e}", file=sys.stderr)


if __name__ == "__main__":
    main()
