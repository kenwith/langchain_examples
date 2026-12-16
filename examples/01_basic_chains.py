#!/usr/bin/env python3
"""
Basic Chains Example
====================

This module demonstrates how to create and run simple chains using LangChain.
It includes a `build_chain` helper function that encapsulates the chain setup,
a `format_result` helper for displaying chain outputs, and a comprehensive
docstring explaining how to configure the language model provider (e.g.,
OpenAI, Anthropic, or local models) via environment variables or direct
instantiation.

Chain Flow
----------
A question is passed to the chain. The prompt template formats the question
into a full prompt, the language model generates a response, and the chain
returns the raw response. The `format_result` helper can then be used to
clean up and present the response.

Provider Configuration
----------------------
- Set `OPENAI_API_KEY` for OpenAI models (default).
- Set `ANTHROPIC_API_KEY` for Anthropic models.
- For local models, use `HuggingFaceHub` or other integrations.
- Alternatively, pass a custom `llm` instance to `build_chain`.
- The `init_chat_model` function is used to create a model instance based on
  the `model` and `model_provider` arguments. If no provider is specified,
  the provider is inferred from the model name.

Dependencies
------------
- `langchain`
- `langchain-openai` or other provider packages, depending on the model.

Example Usage
-------------
Run the script directly::

    python 01_basic_chains.py

The script prints the formatted answer to the sample question.
"""

import os
from typing import Any, Optional

from langchain.chains import LLMChain
from langchain.chat_models import init_chat_model
from langchain.prompts import PromptTemplate


def build_chain(
    llm: Optional[Any] = None,
    model: Optional[str] = None,
    model_provider: Optional[str] = None,
    template: Optional[str] = None,
) -> LLMChain:
    """
    Build a simple LLMChain.

    This function constructs a chain that combines a prompt template with a
    language model. The chain accepts a question as input and returns the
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
        chain = build_chain()
        response = chain.run("What is the capital of France?")
    """
    if llm is None:
        model = model or os.getenv("OPENAI_MODEL", "gpt-4o")
        llm = init_chat_model(
            model=model,
            model_provider=model_provider,
            temperature=0.7,
        )

    if template is None:
        template = """Question: {question}

Answer: Let's think step by step."""

    prompt = PromptTemplate(template=template, input_variables=["question"])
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


def main() -> None:
    """
    Run a basic chain with a sample question.

    This function builds a chain using `build_chain`, runs it with a fixed
    question, and prints the formatted response using `format_result`.
    """
    chain = build_chain()
    question = "What is the capital of France?"
    response = chain.run(question)
    print(format_result(response))


if __name__ == "__main__":
    main()
