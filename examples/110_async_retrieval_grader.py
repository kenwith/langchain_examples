"""Example 110: Async Retrieval Grader.

| #   | Example                 | Description                                                           |
|-----|-------------------------|-----------------------------------------------------------------------|
| 110 | Async Retrieval Grader | Grade document relevance asynchronously using init_chat_model.       |

This example requires an API key for the selected model provider. Set the
appropriate environment variable (e.g., OPENAI_API_KEY) before running.
"""

import asyncio
import os

from langchain.chat_models import init_chat_model
from langchain.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


def create_llm():
    """Create a chat model using init_chat_model with provider-agnostic settings."""
    model = os.getenv("MODEL", "gpt-4o")
    provider = os.getenv("MODEL_PROVIDER")
    if provider:
        return init_chat_model(model, model_provider=provider)
    return init_chat_model(model)


async def grade_document_relevance(question: str, document: str, llm) -> bool:
    """Grade whether a single document is relevant to a question.

    Args:
        question: The question to assess relevance against.
        document: The document content to grade.
        llm: The chat model used for grading.

    Returns:
        True if the document is relevant, False otherwise.
    """
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a grader assessing whether a document is relevant to a question. "
                "Respond with exactly 'yes' or 'no'.",
            ),
            (
                "human",
                "Question:\n{question}\n\nDocument:\n{document}\n\nIs the document relevant?",
            ),
        ]
    )
    chain = prompt | llm | StrOutputParser()
    response = await chain.ainvoke({"question": question, "document": document})
    return response.strip().lower() == "yes"


async def grade_documents(question: str, documents: list[str], llm) -> list[bool]:
    """Grade multiple documents for relevance to a question asynchronously.

    Args:
        question: The question to assess relevance against.
        documents: A list of document contents to grade.
        llm: The chat model used for grading.

    Returns:
        A list of booleans indicating relevance for each document in order.
    """
    results = await asyncio.gather(
        *(grade_document_relevance(question, doc, llm) for doc in documents)
    )
    return list(results)


if __name__ == "__main__":
    async def main():
        """Run the async retrieval grader example."""
        llm = create_llm()
        question = "What is LangChain?"
        documents = [
            "LangChain is a framework for developing applications powered by language models.",
            "The weather today is sunny with a chance of rain.",
        ]
        relevant_flags = await grade_documents(question, documents, llm)
        for doc, relevant in zip(documents, relevant_flags):
            print(f"Document: {doc[:30]}... Relevant: {relevant}")

    asyncio.run(main())
