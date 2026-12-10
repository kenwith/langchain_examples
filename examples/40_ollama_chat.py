"""Example: Using Ollama with LangChain's init_chat_model.

This script demonstrates how to use LangChain's `init_chat_model` function with
the Ollama provider to create a chat model and send a prompt. It is designed to
be run from the command line after installing and starting Ollama and pulling a
model such as `llama3.1`.

To run this example:

1. Install Ollama from https://ollama.com/ and start the server.
2. Pull a model, e.g. `ollama pull llama3.1`.
3. Run this script.

The script optionally accepts a system prompt via the command-line argument
`--system-prompt`. When provided, the system prompt is included as a system
message before the user's message. This is useful for setting context or
instructions for the model.

Example usage with a system prompt:
    python 40_ollama_chat.py --system-prompt "You are a helpful assistant."

If no system prompt is given, the model is invoked with only the user message.
"""

import argparse

from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage


def main(system_prompt: str | None) -> None:
    """Run the chat example with an optional system prompt."""
    llm = init_chat_model("llama3.1", model_provider="ollama")

    messages = [HumanMessage(content="Hello, how are you?")]
    if system_prompt:
        messages.insert(0, SystemMessage(content=system_prompt))

    response = llm.invoke(messages)
    print(response.content)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ollama chat example")
    parser.add_argument(
        "--system-prompt",
        type=str,
        default=None,
        help="Optional system prompt to set context for the model.",
    )
    args = parser.parse_args()
    main(system_prompt=args.system_prompt)
