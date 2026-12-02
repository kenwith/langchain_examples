"""Basic chain example.

This module demonstrates how to build and use a basic LLMChain in LangChain.
The example illustrates the recommended structure for a small LLM
application: a prompt template is defined, a chat model instance is created
with the provider-agnostic ``init_chat_model`` helper, the two are combined
into a chain, and the chain is run with a product description to produce a
company name.

A chain in LangChain is a sequence of components that processes an input and
produces an output. In this example, the chain combines a prompt template and
a chat model to generate a response. The prompt template defines the structure
of the input and the instruction, while the chat model provides the generative
capability. The chain orchestrates the data flow: it formats the prompt with
the given input, sends it to the chat model, and returns the model's output.
This pattern allows for reusable and composable building blocks, where each
component can be swapped or extended independently.

For a quick inline demonstration, the chain can be built and invoked directly:
``LLMChain(llm=init_chat_model("gpt-4o-mini", model_provider="openai"),
prompt=PromptTemplate(...)).run("eco-friendly water bottles")`` returns a
generated company name. The full example below shows the recommended structure
with separate functions for clarity.

Chain flow:
1. Define a prompt template. The template declares the input variables and
   contains the instruction that will be sent to the chat model.
2. Create a chat model instance with ``init_chat_model``. This helper is
   provider-agnostic: the model name and provider are selected by string, and
   credentials are read from environment variables. Optional settings such as
   temperature can be passed as keyword arguments.
3. Build an LLMChain from the prompt and the chat model. The chain handles the
   formatting of the prompt and the invocation of the model.
4. Run the chain with the input variables. The chain fills the template with
   the provided values, sends the formatted prompt to the chat model, and
   returns the generated text.
5. Print the response. The example prints the generated company name to the
   console.

Environment variable configuration:
The ``init_chat_model`` helper reads the selected provider's credentials from
the environment. For the default provider, OpenAI, set ``OPENAI_API_KEY``.
When another provider is selected with ``CHAT_MODEL_PROVIDER``, set the
corresponding key for that provider (for example, ``ANTHROPIC_API_KEY`` for
Anthropic or ``GOOGLE_API_KEY`` for Google). The key is never hardcoded; it is
read from the environment at runtime. For local development, the variable can
be exported in the shell or loaded from a .env file by an external tool such as
python-dotenv.

Optional environment variables:
- ``CHAT_MODEL``: The chat model name to pass to ``init_chat_model``. Defaults
  to ``gpt-4o-mini``.
- ``CHAT_MODEL_PROVIDER``: The model provider to pass to ``init_chat_model``.
  Defaults to ``openai``.

Provider configuration:
This example uses ``init_chat_model`` with a default model of ``gpt-4o-mini``
from OpenAI. The provider can be changed by setting ``CHAT_MODEL_PROVIDER``
and ``CHAT_MODEL``, or by editing the defaults in ``build_chain()``. Because
``init_chat_model`` is provider-agnostic, no other code changes are required
to switch providers as long as the corresponding API key is available in the
environment.

Expected output:
The example prints a generated company name for the given product. Because
chat model responses are non-deterministic, the exact output will vary.
Example outputs include "EcoBottle Co." or "GreenWave Bottles". The response
is printed as a single line to the console.

Reuse:
The ``build_chain()`` function constructs the LLMChain and can be reused in
other modules by importing this module. The ``run_example(product)`` function
accepts a product description and returns the model's suggestion as a string,
allowing callers to integrate the chain into larger workflows. The
``build_chain()`` function itself returns the fully configured LLMChain
object, which can be used directly for more advanced operations such as
chaining multiple calls or inspecting intermediate steps.

Import behavior:
The module is safe to import without side effects. No network requests, API
calls, or chain executions occur at import time. The LLM chain is only invoked
inside the ``main()`` function, which runs only when this file is executed
directly as a script. Therefore, importing this module in another program does
not require an API key and does not consume resources until a function is
called.

How to run:
    Run the script directly to see the example in action:
        python examples/01_basic_chains.py
    The ``main()`` function can also be imported and called programmatically,
    but it requires the selected provider's API key to be set in the
    environment.

Usage example:
    The following snippet demonstrates how to use the module's functions
    programmatically. Because the filename begins with a digit, the module
    is loaded with importlib:

    import importlib
    basic_chains = importlib.import_module("examples.01_basic_chains")
    result = basic_chains.run_example("eco-friendly water bottles")
    print(result)

    The chain can also be constructed directly via the ``build_chain()``
    helper, which returns an LLMChain instance for more advanced use:

    import importlib
    basic_chains = importlib.import_module("examples.01_basic_chains")
    chain = basic_chains.build_chain()
    response = chain.run("eco-friendly water bottles")
    print(response)

    This approach is useful when the chain needs to be reused multiple times
    or when additional configuration is applied after construction.

Customization:
    To use a different product description, modify the argument passed to
    ``run_example()`` inside ``main()``. To switch to a different chat model
    provider, set ``CHAT_MODEL_PROVIDER`` and ``CHAT_MODEL`` in the
    environment, or edit the defaults in ``build_chain()``. The corresponding
    API key must be available in the environment. The prompt template can also
    be adjusted inside ``build_chain()`` to change the instruction or the
    input variables. Because ``build_chain()`` encapsulates all construction
    details, any changes made there propagate automatically to
    ``run_example()`` and any other callers that rely on the helper.
"""

import os
from langchain.chat_models import init_chat_model
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain


def build_chain() -> LLMChain:
    """Build and return the LLM chain used in this example."""
    # Define the prompt template. The template declares the input variable
    # "product" and contains the instruction that will be sent to the model.
    prompt = PromptTemplate(
        input_variables=["product"],
        template="What is a good name for a company that makes {product}?",
    )
    # Create a chat model instance with the provider-agnostic init_chat_model
    # helper. The model and provider can be overridden with the CHAT_MODEL and
    # CHAT_MODEL_PROVIDER environment variables. Temperature controls the
    # randomness of the model's output; higher values like 0.9 produce more
    # creative responses.
    llm = init_chat_model(
        model=os.getenv("CHAT_MODEL", "gpt-4o-mini"),
        model_provider=os.getenv("CHAT_MODEL_PROVIDER", "openai"),
        temperature=0.9,
    )
    # Build an LLMChain that combines the prompt and the chat model. The chain
    # handles formatting the prompt and invoking the model.
    return LLMChain(llm=llm, prompt=prompt)


def run_example(product: str) -> str:
    """Run the prompt chain for a given product and return the response."""
    # Build the chain once and reuse it for the specific product.
    chain = build_chain()
    # Run the chain with the provided product description. The chain fills
    # the template, sends it to the chat model, and returns the generated text.
    return chain.run(product)


def main() -> None:
    """Run the example and print the model's generated company name.

    The function executes the chain for a sample product and prints the
    response to standard output. The selected provider's API key must be
    available in the environment before running the script.
    """
    # Execute the chain for a sample product and capture the result.
    result = run_example("eco-friendly water bottles")
    # Print the generated company name to the console.
    print(result)


if __name__ == "__main__":
    main()
