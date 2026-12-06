"""Example 37: Custom Retriever with InMemoryVectorStore.

This example demonstrates how to build custom retrievers from in-memory
document lists. Three retrievers are provided:

1. `InMemoryCustomRetriever` – a retriever that combines vector similarity
   search (via an `InMemoryVectorStore`) with keyword overlap scoring to
   produce more relevant results. The vector store uses a deterministic
   embedding function, and the keyword component scores documents by the
   number of query words that appear in their text. The two scores are
   combined using a configurable weight.
2. `SimpleInMemoryRetriever` – a lightweight retriever that scores documents
   by simple word overlap with the query, without any vector store.
3. `HybridRetriever` – a retriever that explicitly combines the vector store
   and keyword scoring (provided as an alternative to the enhanced
   `InMemoryCustomRetriever`). This class is not used in the main demo but
   is available for illustration.

All retrievers are subclasses of `BaseRetriever` and provide synchronous and
asynchronous retrieval methods. The synchronous methods (`_get_relevant_documents`)
are called by `invoke`, while the asynchronous methods (`_aget_relevant_documents`)
are called by `ainvoke`. The `search_documents` helper formats the retrieved
documents into a numbered list.

Empty queries are handled gracefully: all retrievers return an empty list
when the query is `None`, empty, or whitespace-only, instead of raising an
error. No-result cases are also handled gracefully, returning an empty list.

Usage:
    The vector-store-based retriever can be created with
    `create_custom_retriever` and used directly or with a chat model.

    Example:
        retriever = create_custom_retriever()
        formatted = search_documents(retriever, "What is a retriever?")
        print(formatted)

    The simple keyword retriever can be created with `create_simple_retriever`
    and used in the same way.

    Example:
        retriever = create_simple_retriever()
        docs = retriever.invoke("What is a retriever?")
        context = "\\n\\n".join(doc.page_content for doc in docs)
        response = chat_model.invoke(
            f"Answer the question based on the context.\\n\\n"
            f"Context:\\n{context}\\n\\n"
            f"Question: What is a retriever?"
        )
        print(response.content)

    Both retrievers also support asynchronous retrieval via `ainvoke`:
        docs = await retriever.ainvoke("What is a retriever?")
"""

from collections import Counter
from typing import List, Optional, Tuple

from langchain.chat_models import init_chat_model
from langchain_core.callbacks import (
    AsyncCallbackManagerForRetrieverRun,
    CallbackManagerForRetrieverRun,
)
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever
from langchain_core.vectorstores import InMemoryVectorStore
from pydantic import field_validator

import hashlib
import os


class SimpleEmbeddings(Embeddings):
    """Deterministic embeddings for demonstration purposes only.

    This embedding function is intentionally simple and deterministic. It is
    only meant to illustrate how to plug a custom embedding class into a
    vector store. Do not use this in production.
    """

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed a list of documents.

        Args:
            texts: List of document texts to embed.

        Returns:
            List of embedding vectors, one per input text.
        """
        return [_embed_text(text) for text in texts]

    def embed_query(self, text: str) -> List[float]:
        """Embed a query text.

        Args:
            text: The query text to embed.

        Returns:
            The embedding vector for the query.
        """
        return _embed_text(text)


def _embed_text(text: str) -> List[float]:
    """Create a simple 32-dimensional vector from a text.

    This function uses MD5 hashes to produce a deterministic vector for a
    given text. It is not semantically meaningful, but it is sufficient for
    demonstrating a custom retriever.

    Args:
        text: The input text.

    Returns:
        A list of 32 floats in the range [0, 1].
    """
    vector = []
    for i in range(32):
        hash_input = f"{text}:{i}".encode()
        vector.append(int(hashlib.md5(hash_input).hexdigest(), 16) % 1000 / 1000.0)
    return vector


def create_documents() -> List[Document]:
    """Return a small list of in-memory documents.

    Returns:
        A list of `Document` objects with sample content about LangChain,
        retrievers, and vector stores.
    """
    return [
        Document(
            page_content="LangChain is a framework for developing applications "
            "powered by language models."
        ),
        Document(
            page_content="Retrievers are responsible for retrieving relevant "
            "documents from a knowledge base."
        ),
        Document(
            page_content="InMemoryVectorStore is a simple vector store that "
            "stores vectors in memory."
        ),
        Document(
            page_content="Custom retrievers can be built by subclassing "
            "BaseRetriever."
        ),
    ]


class InMemoryCustomRetriever(BaseRetriever):
    """Custom retriever that combines vector similarity and keyword overlap.

    This retriever wraps an `InMemoryVectorStore` and enhances the retrieval
    by also considering keyword overlap between the query and each document.
    The final relevance score is a weighted combination of the vector similarity
    (derived from the embedding distance) and the keyword overlap (fraction of
    query words found in the document). The `keyword_weight` parameter controls
    the relative importance of the keyword component.

    The retriever is configured with a vector store, a number of documents to
    retrieve per query (`k`), and a keyword weight. The `invoke` method
    (inherited from `BaseRetriever`) calls the synchronous
    `_get_relevant_documents` method, which in turn calls
    `vector_store.similarity_search_with_score` to obtain both documents and
    their distances. It then computes the combined score for each document and
    returns the top `k` documents sorted by that score. Similarly, `ainvoke`
    calls the asynchronous `_aget_relevant_documents` method, which uses
    `vector_store.asimilarity_search_with_score`.

    The `run_manager` arguments are required by the `BaseRetriever` interface
    and are provided by the framework for logging, tracing, and other callbacks.
    They are not used in this implementation.

    The constructor and assignment of attributes are handled by `BaseRetriever`
    through Pydantic. Input validation ensures that `k` is a positive integer
    and that `keyword_weight` is between 0 and 1 inclusive. Empty or
    whitespace-only queries are handled gracefully and return an empty list.

    Attributes:
        vector_store: The in-memory vector store used for similarity search.
        k: The number of documents to retrieve for each query. Defaults to 3.
            Must be a positive integer.
        keyword_weight: The weight assigned to the keyword overlap score.
            The vector similarity weight is `1 - keyword_weight`. Must be
            between 0 and 1 inclusive. Defaults to 0.5.
    """

    vector_store: InMemoryVectorStore
    k: int = 3
    keyword_weight: float = 0.5

    @field_validator("k")
    @classmethod
    def validate_k(cls, value: int) -> int:
        """Validate that `k` is a positive integer.

        Args:
            value: The number of documents to retrieve.

        Returns:
            The validated value.

        Raises:
            ValueError: If `value` is less than or equal to zero.
        """
        if value <= 0:
            raise ValueError("k must be a positive integer")
        return value

    @field_validator("keyword_weight")
    @classmethod
    def validate_keyword_weight(cls, value: float) -> float:
        """Validate that `keyword_weight` is between 0 and 1.

        Args:
            value: The weight for the keyword component.

        Returns:
            The validated value.

        Raises:
            ValueError: If `value` is not between 0 and 1 inclusive.
        """
        if not 0 <= value <= 1:
            raise ValueError("keyword_weight must be between 0 and 1")
        return value

    def _keyword_score(self, query_words: set, doc: Document) -> float:
        """Compute the keyword overlap score as a fraction of query words found.

        Args:
            query_words: A set of unique words from the query.
            doc: The document to score.

        Returns:
            A float between 0 and 1 representing the fraction of query words
            that appear in the document text.
        """
        if not query_words:
            return 0.0
        doc_words = set(doc.page_content.lower().split())
        overlap = len(query_words.intersection(doc_words))
        return overlap / len(query_words)

    def _combine_scores(
        self, vector_similarity: float, keyword_score: float
    ) -> float:
        """Combine vector similarity and keyword score using the configured weight.

        Args:
            vector_similarity: A float between 0 and 1 (higher is more similar).
            keyword_score: A float between 0 and 1 (higher is more relevant).

        Returns:
            The weighted combined score.
        """
        return (1 - self.keyword_weight) * vector_similarity + self.keyword_weight * keyword_score

    def _get_relevant_documents(
        self, query: Optional[str], *, run_manager: CallbackManagerForRetrieverRun
    ) -> List[Document]:
        """Retrieve documents relevant to the query.

        This method is called by `BaseRetriever.invoke` and returns the top
        `k` documents based on a combined score of vector similarity and
        keyword overlap.

        The retriever contract requires that this method always returns a list
        of `Document` objects, even when the query is empty or no matches are
        found. Empty or whitespace-only queries are handled gracefully and
        return an empty list.

        Args:
            query: The query string to search for. If `None`, empty, or
                whitespace-only, an empty list is returned.
            run_manager: Callback manager for the retriever run. Provided by
                the framework for logging, tracing, and other callbacks. This
                implementation does not use it, but it is required by the
                `BaseRetriever` interface.

        Returns:
            A list of `Document` objects sorted by relevance to the query.
            If the query is empty or no documents are found, an empty list
            is returned.
        """
        if not query or not query.strip():
            return []

        query_words = set(query.lower().split())
        # Get documents with their distances (lower distance = more similar)
        docs_with_scores = self.vector_store.similarity_search_with_score(
            query, k=self.k
        )

        # Compute combined scores
        scored_docs = []
        for doc, distance in docs_with_scores:
            # Convert distance to similarity (assuming distance is in [0, 2] for cosine)
            # InMemoryVectorStore uses cosine distance, so similarity = 1 - distance/2? Actually,
            # cosine distance ranges from 0 (identical) to 2 (opposite). We'll normalize to [0,1].
            # For simplicity, we use 1 - distance/2.
            vector_similarity = 1 - distance / 2
            keyword_score = self._keyword_score(query_words, doc)
            combined_score = self._combine_scores(vector_similarity, keyword_score)
            scored_docs.append((combined_score, doc))

        # Sort by combined score descending, then by original order (stable sort)
        scored_docs.sort(key=lambda x: (-x[0], id(x[1])))
        return [doc for _, doc in scored_docs[: self.k]]

    async def _aget_relevant_documents(
        self, query: Optional[str], *, run_manager: AsyncCallbackManagerForRetrieverRun
    ) -> List[Document]:
        """Asynchronously retrieve documents relevant to the query.

        This method is called by `BaseRetriever.ainvoke` and returns the top
        `k` documents based on a combined score of vector similarity and
        keyword overlap. It delegates to the vector store's asynchronous
        similarity search with scores.

        The retriever contract requires that this method always returns a list
        of `Document` objects, even when the query is empty or no matches are
        found. Empty or whitespace-only queries are handled gracefully and
        return an empty list.

        Args:
            query: The query string to search for. If `None`, empty, or
                whitespace-only, an empty list is returned.
            run_manager: Async callback manager for the retriever run. Provided
                by the framework for logging, tracing, and other callbacks. This
                implementation does not use it, but it is required by the
                `BaseRetriever` interface.

        Returns:
            A list of `Document` objects sorted by relevance to the query.
            If the query is empty or no documents are found, an empty list
            is returned.
        """
        if not query or not query.strip():
            return []

        query_words = set(query.lower().split())
        docs_with_scores = await self.vector_store.asimilarity_search_with_score(
            query, k=self.k
        )

        scored_docs = []
        for doc, distance in docs_with_scores:
            vector_similarity = 1 - distance / 2
            keyword_score = self._keyword_score(query_words, doc)
            combined_score = self._combine_scores(vector_similarity, keyword_score)
            scored_docs.append((combined_score, doc))

        scored_docs.sort(key=lambda x: (-x[0], id(x[1])))
        return [doc for _, doc in scored_docs[: self.k]]


class SimpleInMemoryRetriever(BaseRetriever):
    """Simple in-memory retriever based on word overlap.

    This retriever stores a list of documents directly in memory and scores
    each document by the number of query words that appear in its text. The
    top `k` documents with the highest scores are returned. It is provided as
    an even simpler alternative to `InMemoryCustomRetriever` and does not
    require embeddings or a vector store.

    The scoring function counts unique query words found in the document text.
    Documents with more matches are considered more relevant. Ties are broken
    by the original order of the document list.

    Empty or whitespace-only queries are handled gracefully and return an
    empty list.

    Both synchronous and asynchronous retrieval methods are implemented. The
    asynchronous method simply calls the synchronous method because the
    scoring is purely in-memory and does not require any I/O.

    Attributes:
        documents: The list of documents to search over.
        k: The number of documents to retrieve for each query. Defaults to 3.
            Must be a positive integer.
    """

    documents: List[Document]
    k: int = 3

    @field_validator("k")
    @classmethod
    def validate_k(cls, value: int) -> int:
        """Validate that `k` is a positive integer.

        Args:
            value: The number of documents to retrieve.

        Returns:
            The validated value.

        Raises:
            ValueError: If `value` is less than or equal to zero.
        """
        if value <= 0:
            raise ValueError("k must be a positive integer")
        return value

    def _score_document(self, query_words: set, doc: Document) -> int:
        """Compute the overlap score between a query and a document.

        Args:
            query_words: A set of unique words from the query.
            doc: The document to score.

        Returns:
            The number of query words that appear in the document text.
        """
        doc_words = set(doc.page_content.lower().split())
        return len(query_words.intersection(doc_words))

    def _get_relevant_documents(
        self, query: Optional[str], *, run_manager: CallbackManagerForRetrieverRun
    ) -> List[Document]:
        """Retrieve documents relevant to the query.

        This method is called by `BaseRetriever.invoke` and returns the top
        `k` documents with the highest word-overlap scores.

        The retriever contract requires that this method always returns a list
        of `Document` objects, even when the query is empty or no matches are
        found. Empty or whitespace-only queries are handled gracefully and
        return an empty list.

        Args:
            query: The query string to search for. If `None`, empty, or
                whitespace-only, an empty list is returned.
            run_manager: Callback manager for the retriever run. Provided by
                the framework for logging, tracing, and other callbacks. This
                implementation does not use it, but it is required by the
                `BaseRetriever` interface.

        Returns:
            A list of `Document` objects sorted by relevance to the query.
            If the query is empty or no documents match, an empty list is
            returned.
        """
        if not query or not query.strip():
            return []
        query_words = set(query.lower().split())
        scored = [
            (self._score_document(query_words, doc), i, doc)
            for i, doc in enumerate(self.documents)
        ]
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [doc for _, _, doc in scored[: self.k]]

    async def _aget_relevant_documents(
        self, query: Optional[str], *, run_manager: AsyncCallbackManagerForRetrieverRun
    ) -> List[Document]:
        """Asynchronously retrieve documents relevant to the query.

        This method is called by `BaseRetriever.ainvoke` and returns the top
        `k` documents with the highest word-overlap scores. Since the scoring
        is purely in-memory and synchronous, this method simply calls the
        synchronous implementation.

        The retriever contract requires that this method always returns a list
        of `Document` objects, even when the query is empty or no matches are
        found. Empty or whitespace-only queries are handled gracefully and
        return an empty list.

        Args:
            query: The query string to search for. If `None`, empty, or
                whitespace-only, an empty list is returned.
            run_manager: Async callback manager for the retriever run. Provided
                by the framework for logging, tracing, and other callbacks. This
                implementation does not use it, but it is required by the
                `BaseRetriever` interface.

        Returns:
            A list of `Document` objects sorted by relevance to the query.
            If the query is empty or no documents match, an empty list is
            returned.
        """
        return self._get_relevant_documents(
            query, run_manager=run_manager
        )


class HybridRetriever(BaseRetriever):
    """A retriever that explicitly combines vector and keyword search.

    This class is provided as an alternative to the enhanced
    `InMemoryCustomRetriever`. It takes both a vector store and a list of
    documents, and combines the results from both retrieval methods. The
    final score is a weighted average of the vector similarity and the keyword
    overlap, similar to `InMemoryCustomRetriever`. This class is not used in
    the main demo but is available for illustration.

    Attributes:
        vector_store: The vector store used for similarity search.
        documents: The full list of documents for keyword scoring.
        k: The number of documents to retrieve. Defaults to 3.
        keyword_weight: The weight for the keyword component. Defaults to 0.5.
    """

    vector_store: InMemoryVectorStore
    documents: List[Document]
    k: int = 3
    keyword_weight: float = 0.5

    @field_validator("k")
    @classmethod
    def validate_k(cls, value: int) -> int:
        """Validate that `k` is a positive integer."""
        if value <= 0:
            raise ValueError("k must be a positive integer")
        return value

    @field_validator("keyword_weight")
    @classmethod
    def validate_keyword_weight(cls, value: float) -> float:
        """Validate that `keyword_weight` is between 0 and 1."""
        if not 0 <= value <= 1:
            raise ValueError("keyword_weight must be between 0 and 1")
        return value

    def _keyword_score(self, query_words: set, doc: Document) -> float:
        """Compute keyword overlap as a fraction of query words found."""
        if not query_words:
            return 0.0
        doc_words = set(doc.page_content.lower().split())
        overlap = len(query_words.intersection(doc_words))
        return overlap / len(query_words)

    def _get_relevant_documents(
        self, query: Optional[str], *, run_manager: CallbackManagerForRetrieverRun
    ) -> List[Document]:
        """Retrieve documents using both vector and keyword scores."""
        if not query or not query.strip():
            return []

        query_words = set(query.lower().split())

        # Vector search
        vector_docs = self.vector_store.similarity_search_with_score(query, k=self.k)
        vector_scores = {doc.page_content: (1 - distance / 2) for doc, distance in vector_docs}

        # Keyword scores for all documents
        keyword_scores = {
            doc.page_content: self._keyword_score(query_words, doc) for doc in self.documents
        }

        # Combine scores
        combined = []
        for doc in self.documents:
            vec_score = vector_scores.get(doc.page_content, 0.0)
            kw_score = keyword_scores.get(doc.page_content, 0.0)
            combined_score = (1 - self.keyword_weight) * vec_score + self.keyword_weight * kw_score
            combined.append((combined_score, doc))

        combined.sort(key=lambda x: (-x[0], id(x[1])))
        return [doc for _, doc in combined[: self.k]]

    async def _aget_relevant_documents(
        self, query: Optional[str], *, run_manager: AsyncCallbackManagerForRetrieverRun
    ) -> List[Document]:
        """Asynchronous version of `_get_relevant_documents`."""
        return self._get_relevant_documents(query, run_manager=run_manager)


def create_custom_retriever() -> InMemoryCustomRetriever:
    """Create a custom retriever from an in-memory document list.

    Returns:
        An `InMemoryCustomRetriever` instance configured with the sample
        documents, the deterministic embedding function, and a default
        keyword weight of 0.5.
    """
    documents = create_documents()
    vector_store = InMemoryVectorStore.from_documents(
        documents, embedding=SimpleEmbeddings()
    )
    return InMemoryCustomRetriever(vector_store=vector_store)


def create_simple_retriever() -> SimpleInMemoryRetriever:
    """Create a simple in-memory retriever from the sample documents.

    Returns:
        A `SimpleInMemoryRetriever` instance configured with the sample
        documents and default `k` value.
    """
    return SimpleInMemoryRetriever(documents=create_documents())


def search_documents(retriever: BaseRetriever, query: str) -> str:
    """Retrieve documents for a query and format them as a numbered list.

    If no documents are retrieved, a message indicating that no documents
    were found is returned.

    Args:
        retriever: The retriever to use for document retrieval.
        query: The query string to search for.

    Returns:
        A formatted string with each retrieved document on a separate line,
        prefixed by its position. If no documents are found, returns
        "No documents found."
    """
    docs = retriever.invoke(query)
    if not docs:
        return "No documents found."
    lines = [f"{i + 1}. {doc.page_content}" for i, doc in enumerate(docs)]
    return "\n".join(lines)


def main() -> None:
    """Run a simple retrieval-augmented generation demo.

    The demo retrieves documents for a sample query using the hybrid
    vector+keyword retriever, builds a context block from the retrieved
    documents, and asks a chat model to answer the query based on that
    context. If no documents are retrieved, a message is printed and the
    demo exits early.
    """
    retriever = create_custom_retriever()
    query = "What is a retriever?"

    print("Retrieving documents for query:", query)
    retrieved_docs = retriever.invoke(query)
    print(f"Retrieved {len(retrieved_docs)} documents.\n")

    if not retrieved_docs:
        print("No documents found. Exiting.")
        return

    context = "\n\n".join(doc.page_content for doc in retrieved_docs)
    chat_model = init_chat_model(os.getenv("CHAT_MODEL", "openai:gpt-4o-mini"))
    response = chat_model.invoke(
        f"Answer the question based on the context.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {query}"
    )
    print("Answer:", response.content)


if __name__ == "__main__":
    main()
