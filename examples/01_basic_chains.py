#!/usr/bin/env python3
"""
Basic Chains Example

This module demonstrates how to create and run simple chains using LangChain.
It includes a `build_chain` helper function that encapsulates the chain setup,
a `format_result` helper for displaying chain outputs, and a comprehensive
docstring explaining how to configure the language model provider (e.g.,
OpenAI, Anthropic, or local models) via environment variables or direct
instantiation.

Chain flow:
    A question is passed to the chain. The prompt template formats the
    question into a full prompt, the language model generates a response,
    and the chain returns the raw response. The `format_result` helper can
    then be used to clean up and present the response.

Provider configuration:
    - Set `OPENAI_API_KEY` for OpenAI models (default).
    - Set `ANTHROPIC_API_KEY` for Anthropic models.
    - For local models, use `HuggingFaceHub` or other integrations.
    - Alternatively, pass a custom `llm` instance to `build_chain`.
    - The `init_chat_model` function is used to create a model instance
      based on the `model` and `model_provider` arguments. If no provider
      is specified, the provider is inferred from the model name.

Example usage:
    python 01_basic_chains.py
"""

import os
from langchain.chains import LLMChain
from langchain.chat_models import init_chat_model
from langchain.prompts import PromptTemplate


def build_chain(llm=None, model=None, model_provider=None, template=None):
    """
    Build a simple LLMChain.

    Args:
        llm (optional): A language model instance. If provided, this takes
            precedence over `model` and `model_provider`.
        model (optional): The name of the model to initialize via
            `init_chat_model`. If not provided and `llm` is None, defaults
            to the `OPENAI_MODEL` environment variable or "gpt-4o".
        model_provider (optional): The provider for the model. If not
            provided, the provider is inferred from the model name.
        template (optional): A prompt template string. If not provided, uses
            a default template.

    Returns:
        LLMChain: A configured chain.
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


def format_result(result):
    """
    Format a raw chain result for display.

    Args:
        result: The raw result from the chain. This can be a string or an
            object with a `content` attribute (e.g., an AIMessage).

    Returns:
        str: A cleaned-up string with the result.
    """
    if hasattr(result, "content"):
        result = result.content
    return f"Answer: {result.strip()}"


def main():
    """Run a basic chain with a sample question."""
    chain = build_chain()
    question = "What is the capital of France?"
    response = chain.run(question)
    print(format_result(response))


if __name__ == "__main__":
    main()
