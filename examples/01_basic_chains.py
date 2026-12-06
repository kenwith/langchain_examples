"""Basic chain examples.

This module demonstrates how to build and run basic language model chains
while keeping prompt construction separate from model invocation.
"""

from __future__ import annotations

from typing import Any

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI


def create_prompt() -> ChatPromptTemplate:
    """Create the prompt template for the basic chain.

    Returns:
        ChatPromptTemplate: A template with a system instruction and a
        human message placeholder for the user's question.
    """
    return ChatPromptTemplate.from_messages(
        [
            ("system", "You are a helpful, concise assistant."),
            ("human", "{question}"),
        ]
    )


def create_model() -> ChatOpenAI:
    """Create the language model used by the chain.

    Returns:
        ChatOpenAI: A configured ChatOpenAI instance.
    """
    return ChatOpenAI(model="gpt-4o-mini", temperature=0)


def run_chain(question: str, prompt: ChatPromptTemplate, model: ChatOpenAI) -> str:
    """Run a question through the prompt and model.

    This helper keeps prompt construction and model invocation separate
    from the example logic. It builds a chain from the provided prompt and
    model, then invokes it with the question.

    Args:
        question: The user's question.
        prompt: The prompt template to use.
        model: The language model to invoke.

    Returns:
        str: The text response from the model.
    """
    chain = prompt | model | StrOutputParser()
    return chain.invoke({"question": question})


def main() -> None:
    """Run the basic chain examples."""
    prompt = create_prompt()
    model = create_model()

    questions = [
        "What is LangChain?",
        "What is the difference between a prompt and a model?",
        "Give a one-sentence summary of retrieval-augmented generation.",
    ]

    for question in questions:
        print(f"Question: {question}")
        answer = run_chain(question, prompt, model)
        print(f"Answer: {answer}\n")


if __name__ == "__main__":
    main()
