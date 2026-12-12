"""Example demonstrating streaming responses from OpenAI using LangChain.

This example shows two ways to stream tokens from a chat model:
- `stream_tokens` yields tokens without printing, allowing programmatic observation.
- `stream_response` yields tokens while printing them incrementally via a callback.

The script requires an OpenAI API key, which can be provided via the
`OPENAI_API_KEY` environment variable or entered interactively when the
script is run. The model used is `gpt-4o-mini` with a temperature of 0.

Observing streamed tokens:
- To collect tokens silently, iterate over the generator returned by
  `stream_tokens` and process each token as needed.
- To display tokens in real time while still having access to the full
  response, use `stream_response` which prints each token as it arrives
  and also yields it to the caller.

Usage:
    Run the script directly to see a sample streaming response and the
    accumulated full response printed at the end. The `stream_tokens` and
    `stream_response` functions can also be imported and used in other
    scripts for custom streaming workflows.
"""

import os
from getpass import getpass
from typing import Iterator, List, Optional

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


def _extract_token(chunk) -> Optional[str]:
    """Extract a text token from a streamed chunk.

    Chunks from the model may contain content in various formats. This
    helper returns the content as a string if it is directly a string,
    otherwise it returns `None` to indicate that no text token is present.

    Args:
        chunk: A streaming chunk from the model.

    Returns:
        The text token if the chunk content is a string, otherwise `None`.
    """
    content = chunk.content
    if isinstance(content, str) and content:
        return content
    return None


def stream_tokens(model, messages: List[BaseMessage]) -> Iterator[str]:
    """Yield text tokens from the model's streaming response without printing.

    This function provides a low-level token iterator for programmatic
    observation. Each token is a string extracted from the stream chunks.
    To observe the tokens, iterate over this generator and handle each
    token as desired (e.g., accumulate, log, or further process).

    Args:
        model: The chat model instance supporting streaming.
        messages: A list of chat messages (e.g., SystemMessage, HumanMessage).

    Yields:
        Individual text tokens from the model's response.
    """
    for chunk in model.stream(messages):
        token = _extract_token(chunk)
        if token is not None:
            yield token


def stream_response(model, messages: List[BaseMessage]) -> Iterator[str]:
    """Yield text tokens from the model's streaming response while printing them.

    Tokens are printed incrementally via `TokenStreamingHandler` and also
    yielded to the caller for further processing. This is useful for
    real-time display while still allowing the caller to collect the full
    response. To observe the tokens in real time, simply iterate over the
    generator; each token will be printed as it arrives.

    Args:
        model: The chat model instance supporting streaming.
        messages: A list of chat messages (e.g., SystemMessage, HumanMessage).

    Yields:
        Individual text tokens from the model's response, printed as they arrive.
    """
    handler = TokenStreamingHandler()
    for chunk in model.stream(messages, config={"callbacks": [handler]}):
        token = _extract_token(chunk)
        if token is not None:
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
