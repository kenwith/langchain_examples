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


def main():
    # Set OpenAI API key
    os.environ["OPENAI_API_KEY"] = "your-api-key"

    # Sample documents with metadata
    documents = [
        Document(page_content="The sky is blue.", metadata={"source": "science"}),
        Document(page_content="The ocean is vast.", metadata={"source": "geography"}),
        Document(page_content="Python is a programming language.", metadata={"source": "tech"}),
        Document(page_content="Mountains are tall.", metadata={"source": "geography"}),
    ]

    # Create embeddings and vector store
    embeddings = OpenAIEmbeddings()
    vectorstore = Chroma.from_documents(documents, embeddings)

    # Define metadata fields for self-query retriever
    metadata_field_info = [
        AttributeInfo(
            name="source",
            description="The source of the document",
            type="string",
        )
    ]

    # Create self-query retriever
    llm = OpenAI(temperature=0)
    retriever = SelfQueryRetriever.from_llm(
        llm=llm,
        vectorstore=vectorstore,
        document_contents="Various facts",
        metadata_field_info=metadata_field_info,
    )

    # Build a metadata filter for source == "tech"
    filter_expr = build_metadata_filter("source", "tech")
    print(f"Filter expression: {filter_expr}")

    # Query with the filter
    query = "What is Python?"
    self_query_answer = retriever.get_relevant_documents(query, filter=filter_expr)
    print(f"Answer: {self_query_answer}")


if __name__ == "__main__":
    main()
