"""Basic chain examples.

This module demonstrates how to build and run basic language model chains
while keeping prompt construction separate from model invocation.

The model initialization is provider-agnostic. The chain helpers accept any
LangChain chat model that implements the chat model interface. The
``create_model`` function in this example uses ``init_chat_model`` to create
a model, which allows switching providers by changing the model name and
provider identifier without altering the chain construction logic.

Chain building pattern:
The core pattern is composition via the pipe operator (``|``). A
``ChatPromptTemplate`` is combined with a chat model and a
``StrOutputParser`` to form a runnable chain. This chain accepts a
dictionary with the prompt variables and returns the parsed string output.
The ``run_example`` function encapsulates this pattern, making it easy to
invoke the chain with a single question.
"""

from __future__ import annotations

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable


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


def create_model() -> BaseChatModel:
    """Create the language model used by the chain.

    This example uses OpenAI, but the chain helpers are provider-agnostic.
    The ``init_chat_model`` function allows switching to another provider by
    changing the model name and provider identifier.

    Returns:
        BaseChatModel: A configured chat model instance.
    """
    return init_chat_model("gpt-4o-mini", model_provider="openai", temperature=0)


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


def run_example(question: str, prompt: ChatPromptTemplate, model: BaseChatModel) -> str:
    """Run a single example through the prompt and model.

    This is the reusable entry point for the chain. It builds a chain from
    the provided prompt and model, then invokes it with the question.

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
        answer = run_example(question, prompt, model)
        print(f"Answer: {answer}\n")


if __name__ == "__main__":
    main()
