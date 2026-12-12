"""Basic chain examples.

This module demonstrates how to build and run basic language model chains
while keeping prompt construction separate from model invocation.

The model initialization is provider-agnostic. The chain helpers accept any
LangChain chat model that implements the chat model interface. The
``create_model`` function in this example uses ``init_chat_model`` to create
a model, which allows switching providers by changing the model name and
provider identifier without altering the chain construction logic.

Chain flow:
The core pattern is composition via the pipe operator (``|``). A
``ChatPromptTemplate`` is combined with a chat model and a
``StrOutputParser`` to form a runnable chain. This chain accepts a
dictionary with the prompt variables and returns the parsed string output.
The ``build_chain`` function constructs this pipeline, and ``run_example``
invokes it with a single question. The flow is:

1. The prompt template receives a dictionary containing the question and
   formats it into a list of chat messages.
2. The chat model takes those messages and generates a response.
3. The ``StrOutputParser`` extracts the text content from the model's
   response, producing a plain string.

The ``format_result`` helper provides a consistent way to display a
question and its corresponding answer, keeping presentation logic separate
from chain execution.

Usage:
    The module can be run directly to execute a set of example questions.
    Alternatively, the individual functions can be imported and used to
    build custom chains with different prompts and models.

Example:
    >>> from examples.basic_chains import create_prompt, create_model, run_example
    >>> prompt = create_prompt()
    >>> model = create_model()
    >>> answer = run_example("What is LangChain?", prompt, model)
    >>> print(answer)
"""

from __future__ import annotations

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable


def create_prompt() -> ChatPromptTemplate:
    """Create the prompt template for the basic chain.

    The template consists of a system instruction and a human message
    placeholder for the user's question. The system instruction sets the
    general behavior of the assistant, while the human message is filled
    at invocation time.

    Returns:
        ChatPromptTemplate: A template with a system instruction and a
        human message placeholder for the user's question.

    Example:
        >>> prompt = create_prompt()
        >>> prompt
        ChatPromptTemplate(input_variables=['question'], messages=[...])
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
    changing the model name and provider identifier. The temperature is set
    to zero to produce deterministic responses.

    Returns:
        BaseChatModel: A configured chat model instance.

    Example:
        >>> model = create_model()
        >>> type(model).__name__
        'ChatOpenAI'
    """
    return init_chat_model("gpt-4o-mini", model_provider="openai", temperature=0)


def build_chain(prompt: ChatPromptTemplate, model: BaseChatModel) -> Runnable:
    """Build a runnable chain from a prompt and a model.

    The chain is created by composing the prompt, the model, and a
    ``StrOutputParser`` using the pipe operator. This composition results
    in a runnable that accepts a dictionary of input variables and returns
    a string response.

    Args:
        prompt: The prompt template to use.
        model: The language model to invoke.

    Returns:
        Runnable: A chain that maps a question to a text response.

    Example:
        >>> prompt = create_prompt()
        >>> model = create_model()
        >>> chain = build_chain(prompt, model)
        >>> chain.invoke({"question": "What is LangChain?"})
        'LangChain is a framework for developing applications powered by language models.'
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

    Example:
        >>> prompt = create_prompt()
        >>> model = create_model()
        >>> answer = run_example("What is LangChain?", prompt, model)
        >>> print(answer)
        LangChain is a framework for developing applications powered by language models.
    """
    chain = build_chain(prompt, model)
    return chain.invoke({"question": question})


def format_result(question: str, answer: str) -> str:
    """Format a question and answer for display.

    This helper keeps presentation logic separate from chain execution.
    It returns a single string containing the question, the answer, and a
    trailing blank line, suitable for printing directly.

    Args:
        question: The user's question.
        answer: The model's response.

    Returns:
        str: A formatted string with the question and answer.

    Example:
        >>> format_result("What is LangChain?", "A framework.")
        'Question: What is LangChain?\\nAnswer: A framework.\\n'
    """
    return f"Question: {question}\nAnswer: {answer}\n"


def main() -> None:
    """Run the basic chain examples.

    This function creates a default prompt and model, then iterates over a
    list of example questions. For each question, it invokes the chain,
    formats the result with ``format_result``, and prints it to stdout.

    The questions cover introductory concepts about LangChain and related
    topics.

    Example:
        Running the module directly will invoke this function:
        >>> python examples/basic_chains.py
    """
    prompt = create_prompt()
    model = create_model()

    questions = [
        "What is LangChain?",
        "What is the difference between a prompt and a model?",
        "Give a one-sentence summary of retrieval-augmented generation.",
    ]

    for question in questions:
        answer = run_example(question, prompt, model)
        print(format_result(question, answer))


if __name__ == "__main__":
    main()
