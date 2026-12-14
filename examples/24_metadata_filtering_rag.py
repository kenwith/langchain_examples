import os
from langchain.schema import Document
from langchain.embeddings.openai import OpenAIEmbeddings
from langchain.vectorstores import Chroma
from langchain.llms import OpenAI
from langchain.retrievers.self_query.base import SelfQueryRetriever
from langchain.chains.query_constructor.base import AttributeInfo


def build_metadata_filter(key: str, value: str) -> str:
    """Convert a simple key-value pair into a valid filter expression."""
    return f'{key} == "{value}"'


def build_filter_expression(metadata_filters: dict) -> str:
    """Combine multiple metadata filters into a single expression."""
    return " AND ".join(
        build_metadata_filter(key, value) for key, value in metadata_filters.items()
    )


class FilteredSelfQueryRetriever:
    """Wrapper that applies a metadata filter to every query."""

    def __init__(self, retriever, filter_expr):
        self.retriever = retriever
        self.filter_expr = filter_expr

    def get_relevant_documents(self, query):
        return self.retriever.get_relevant_documents(query, filter=self.filter_expr)


def build_retriever(documents, metadata_field_info, document_contents, metadata_filters=None):
    """Build a self-query retriever, optionally constrained by metadata filters."""
    embeddings = OpenAIEmbeddings()
    vectorstore = Chroma.from_documents(documents, embeddings)
    llm = OpenAI(temperature=0)
    retriever = SelfQueryRetriever.from_llm(
        llm=llm,
        vectorstore=vectorstore,
        document_contents=document_contents,
        metadata_field_info=metadata_field_info,
    )
    if metadata_filters:
        filter_expr = build_filter_expression(metadata_filters)
        return FilteredSelfQueryRetriever(retriever, filter_expr)
    return retriever


def main():
    # Ensure the OPENAI_API_KEY environment variable is set before running.
    # Example: export OPENAI_API_KEY="your-api-key"

    # Sample documents with metadata
    documents = [
        Document(page_content="The sky is blue.", metadata={"source": "science"}),
        Document(page_content="The ocean is vast.", metadata={"source": "geography"}),
        Document(page_content="Python is a programming language.", metadata={"source": "tech"}),
        Document(page_content="Mountains are tall.", metadata={"source": "geography"}),
    ]

    # Define metadata fields for self-query retriever
    metadata_field_info = [
        AttributeInfo(
            name="source",
            description="The source of the document",
            type="string",
        )
    ]

    # Build a retriever that automatically applies metadata filters
    metadata_filters = {"source": "tech"}
    retriever = build_retriever(
        documents,
        metadata_field_info,
        "Various facts",
        metadata_filters=metadata_filters,
    )

    # Show the generated filter expression for demonstration
    filter_expr = build_filter_expression(metadata_filters)
    print(f"Filter expression: {filter_expr}")

    # Query with the filter baked into the retriever
    query = "What is Python?"
    answer = retriever.get_relevant_documents(query)
    print(f"Answer: {answer}")


if __name__ == "__main__":
    main()
