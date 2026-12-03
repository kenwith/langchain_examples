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
    """Grade whether a document is relevant to a question."""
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


if __name__ == "__main__":
    async def main():
        llm = create_llm()
        question = "What is LangChain?"
        document = "LangChain is a framework for developing applications powered by language models."
        relevant = await grade_document_relevance(question, document, llm)
        print(f"Relevant: {relevant}")

    asyncio.run(main())
