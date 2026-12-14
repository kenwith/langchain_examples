#!/usr/bin/env python3
"""
Basic Chains Example

This module demonstrates how to create and run simple chains using LangChain.
It includes a `build_chain` helper function that encapsulates the chain setup,
and a comprehensive docstring explaining how to configure the language model
provider (e.g., OpenAI, Anthropic, or local models) via environment variables
or direct instantiation.

Provider configuration:
- Set `OPENAI_API_KEY` for OpenAI models (default).
- Set `ANTHROPIC_API_KEY` for Anthropic models.
- For local models, use `HuggingFaceHub` or other integrations.
- Alternatively, pass a custom `llm` instance to `build_chain`.

Example usage:
    python 01_basic_chains.py
"""

import os
from langchain.llms import OpenAI
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain


def build_chain(llm=None, template=None):
    """
    Build a simple LLMChain.

    Args:
        llm (optional): A language model instance. If not provided, creates
            an OpenAI instance using the OPENAI_API_KEY environment variable.
        template (optional): A prompt template string. If not provided, uses
            a default template.

    Returns:
        LLMChain: A configured chain.
    """
    if llm is None:
        # Default to OpenAI if no LLM is passed
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError(
                "OPENAI_API_KEY environment variable not set. "
                "Please set it or pass an LLM instance."
            )
        llm = OpenAI(api_key=api_key, temperature=0.7)

    if template is None:
        template = """Question: {question}

Answer: Let's think step by step."""

    prompt = PromptTemplate(template=template, input_variables=["question"])
    return LLMChain(llm=llm, prompt=prompt)


def main():
    """Run a basic chain with a sample question."""
    chain = build_chain()
    question = "What is the capital of France?"
    response = chain.run(question)
    print(response)


if __name__ == "__main__":
    main()
