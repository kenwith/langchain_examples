"""Example demonstrating streaming responses from OpenAI using LangChain.

This example shows two ways to stream tokens from a chat model:
- `stream_tokens` yields tokens without printing.
- `stream_response` yields tokens while printing them incrementally.

The script requires an OpenAI API key, which can be provided via the
`OPENAI_API_KEY` environment variable or entered interactively when the
script is run. The model used is `gpt-4o-mini` with a temperature of 0.

Usage:
    Run the script directly to see a sample streaming response and the
    accumulated full response printed at the end. The `stream_tokens` and
    `stream_response` functions can also be imported and used in other
    scripts for custom streaming workflows.
"""

import os
from getpass import getpass
from typing import Iterator, List

from dotenv import load_dotenv
from langchain_core.callbacks import StreamingStdOutCallbackHandler
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

load_dotenv()

if not os.environ.get("OPENAI_API_KEY"):
    os.environ["OPENAI_API_KEY"] = getpass("OpenAI API Key: ")

model = ChatOpenAI(model="gpt-4o-mini", temperature=0)


class TokenStreamingHandler(StreamingStdOutCallbackHandler):
    """Custom streaming callback handler that prints tokens as they arrive.

    The handler accumulates the full response in `full_response` while
    printing each token incrementally to stdout without newlines.
    """

    def __init__(self) -> None:
        super().__init__()
        self.full_response = ""

    def on_llm_new_token(self, token: str, **kwargs) -> None:
        """Print a newly generated token and append it to the full response."""
        super().on_llm_new_token(token, **kwargs)
        self.full_response += token


def stream_tokens(model, messages: List[BaseMessage]) -> Iterator[str]:
    """Yield text tokens from the model's streaming response.

    This function provides a low-level token iterator without printing.
    Each token is a string extracted from the stream chunks. It is useful
    when the caller wants to process tokens programmatically without any
    console output.

    Args:
        model: The chat model instance supporting streaming.
        messages: A list of chat messages (e.g., SystemMessage, HumanMessage).

    Yields:
        Individual text tokens from the model's response.
    """
    for chunk in model.stream(messages):
        token = chunk.content
        if isinstance(token, str) and token:
            yield token


def stream_response(model, messages: List[BaseMessage]) -> Iterator[str]:
    """Yield text tokens from the model's streaming response while printing them.

    Tokens are printed incrementally via `TokenStreamingHandler` and also
    yielded to the caller for further processing. This is useful for
    real-time display while still allowing the caller to collect the full
    response.

    Args:
        model: The chat model instance supporting streaming.
        messages: A list of chat messages (e.g., SystemMessage, HumanMessage).

    Yields:
        Individual text tokens from the model's response, printed as they arrive.
    """
    handler = TokenStreamingHandler()
    for chunk in model.stream(messages, config={"callbacks": [handler]}):
        token = chunk.content
        if isinstance(token, str) and token:
            yield token
    print()  # newline after streaming


def main() -> None:
    """Run a sample streaming interaction and display the full response.

    This function constructs a simple conversation with a system prompt and
    a user request for a poem about streaming data. It streams the response
    using `stream_response`, prints the accumulated full response, and
    serves as a demonstration of the streaming API.
    """
    messages = [
        SystemMessage(content="You are a helpful assistant."),
        HumanMessage(content="Write a short poem about streaming data."),
    ]

    print("Streaming response:\n")
    full_response = "".join(stream_response(model, messages))
    print(f"\nFull response: {full_response}")


if __name__ == "__main__":
    main()
