"""Basic chain examples.

This module demonstrates how to build and run basic language model chains
while keeping prompt construction separate from model invocation.

The model initialization is provider-agnostic. The chain helpers accept any
LangChain chat model that implements the chat model interface. The
``create_model`` function in this example returns a ``ChatOpenAI`` instance,
but it can be replaced with a model from another provider, such as Anthropic,
Google, or a local model, without changing the chain construction logic.
"""

from __future__ import annotations

from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable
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

    This example uses OpenAI, but the chain helpers are provider-agnostic.
    Replacing this function with a different model provider is sufficient
    to change the model used by the chain.

    Returns:
        ChatOpenAI: A configured ChatOpenAI instance.
    """
    return ChatOpenAI(model="gpt-4o-mini", temperature=0)


def build_chain(prompt: ChatPromptTemplate, model: BaseChatModel) -> Runnable:
    """Build a runnable chain from a prompt and a model.

    The chain is provider-agnostic and works with any LangChain chat model.

    Args:
        prompt: The prompt template to use.
        model: The language model to invoke.

    Returns:
        Runnable: A chain that maps a question to a text response.
    """
    return prompt | model | StrOutputParser()


def run_chain(question: str, prompt: ChatPromptTemplate, model: BaseChatModel) -> str:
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
    chain = build_chain(prompt, model)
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
