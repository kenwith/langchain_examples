#!/usr/bin/env python3
"""
Basic Chains Example
====================

This module demonstrates how to create and run simple chains using LangChain.
It includes a `create_chain` helper function that encapsulates the chain setup,
a `format_result` helper for displaying chain outputs, and a `run_demo`
function that executes a sample query. The module can be imported and the
demo can be run programmatically, or the script can be executed directly.

Chain Flow
----------
A user query is passed to the chain. The prompt template formats the query
into a full prompt, the language model generates a response, and the chain
returns the raw response. The `format_result` helper can then be used to
clean up and present the response.

Provider Configuration
----------------------
The language model provider can be configured in several ways:

- **OpenAI (default)**: Set the `OPENAI_API_KEY` environment variable. The
  default model is `gpt-4o`, and the model name can be overridden with the
  `OPENAI_MODEL` environment variable.
- **Anthropic**: Set the `ANTHROPIC_API_KEY` environment variable and pass
  `model_provider="anthropic"` or use a model name such as `claude-3-5-sonnet-20240620`.
- **Local or other providers**: Use `HuggingFaceHub`, `Ollama`, or other
  LangChain integrations. Set the appropriate environment variables, such as
  `HUGGINGFACEHUB_API_TOKEN`, and specify the provider and model.
- **Direct instantiation**: Pass a custom `llm` instance to `create_chain`.
  This takes precedence over environment-based configuration.

The `init_chat_model` function is used to create a model instance based on
the `model` and `model_provider` arguments. If no provider is specified, the
provider is inferred from the model name. The `temperature` is set to `0.7`
by default.

This example is provider-agnostic: no provider-specific code is hardcoded.
The model and provider are selected through arguments or environment
variables, allowing the same chain to run with different backends without
modifying the chain construction logic.

Dependencies
------------
- `langchain`
- `langchain-openai` or other provider packages, depending on the model.

Example Usage
-------------
Run the script directly::

    python 01_basic_chains.py

The script prints the formatted answer to the sample question.

Import and run the demo programmatically::

    from examples.01_basic_chains import run_demo
    run_demo()
"""

import os
from typing import Any, Optional

from langchain.chains import LLMChain
from langchain.chat_models import init_chat_model
from langchain.prompts import PromptTemplate


def create_chain(
    llm: Optional[Any] = None,
    model: Optional[str] = None,
    model_provider: Optional[str] = None,
    template: Optional[str] = None,
) -> LLMChain:
    """
    Create a simple LLMChain.

    This function constructs a chain that combines a prompt template with a
    language model. The chain accepts a user query as input and returns the
    model's response.

    Args:
        llm (Optional[Any]): A language model instance. If provided, this
            takes precedence over `model` and `model_provider`.
        model (Optional[str]): The name of the model to initialize via
            `init_chat_model`. If not provided and `llm` is None, defaults
            to the `OPENAI_MODEL` environment variable or "gpt-4o".
        model_provider (Optional[str]): The provider for the model. If not
            provided, the provider is inferred from the model name.
        template (Optional[str]): A prompt template string. If not provided,
            uses a default template that asks the model to think step by step.

    Returns:
        LLMChain: A configured chain ready to be run.

    Example:
        chain = create_chain()
        response = chain.run(user_query="What is the capital of France?")
    """
    if llm is None:
        model = model or os.getenv("OPENAI_MODEL", "gpt-4o")
        llm = init_chat_model(
            model=model,
            model_provider=model_provider,
            temperature=0.7,
        )

    if template is None:
        template = """Question: {user_query}

Answer: Let's think step by step."""

    prompt = PromptTemplate(template=template, input_variables=["user_query"])
    return LLMChain(llm=llm, prompt=prompt)


def format_result(result: Any) -> str:
    """
    Format a raw chain result for display.

    This helper normalizes the output of a chain run into a clean string.
    It supports the following input types:

    - Strings: returned as-is after stripping leading/trailing whitespace.
    - Objects with a `content` attribute (e.g., `AIMessage`): the `content`
      attribute is extracted and stripped.
    - Dictionaries with a `text` or `content` key: the corresponding value
      is extracted and stripped.
    - Lists of strings or message-like objects: the items are joined with a
      newline and each item is formatted recursively.

    Args:
        result (Any): The raw result from the chain.

    Returns:
        str: A cleaned-up string with the result.

    Raises:
        ValueError: If the result type is not supported.
    """
    if isinstance(result, str):
        return f"Answer: {result.strip()}"

    if hasattr(result, "content"):
        content = result.content
        if isinstance(content, str):
            return f"Answer: {content.strip()}"
        return format_result(content)

    if isinstance(result, dict):
        if "text" in result:
            return format_result(result["text"])
        if "content" in result:
            return format_result(result["content"])

    if isinstance(result, list):
        formatted_items = [format_result(item) for item in result]
        return "\n".join(formatted_items)

    raise ValueError(f"Unsupported result type: {type(result)}")


def run_demo() -> None:
    """
    Run a basic chain with a sample question.

    This function builds a chain using `create_chain`, runs it with a fixed
    question, and prints the formatted response using `format_result`.
    """
    chain = create_chain()
    user_query = "What is the capital of France?"
    response = chain.run(user_query=user_query)
    print(format_result(response))


def main() -> None:
    """
    Entry point for direct script execution.

    Calls `run_demo` to execute the sample chain.
    """
    run_demo()


if __name__ == "__main__":
    main()
