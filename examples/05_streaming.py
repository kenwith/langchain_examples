"""Example demonstrating streaming responses from OpenAI using LangChain.

This example shows how to stream tokens from a chat model using the
`stream_tokens` helper, which yields tokens as they arrive and prints
them incrementally to stdout. This allows real-time display while still
allowing the caller to collect the full response.

The module also provides `stream_full_response`, which consumes the token
stream and returns the complete response as a single string. This helper
is useful when the caller only needs the final result and does not require
custom per-token processing.

The script requires an OpenAI API key, which can be provided via the
`OPENAI_API_KEY` environment variable or entered interactively when the
script is run. The model used is `gpt-4o-mini` with a temperature of 0.

Observing streamed tokens:
- To display tokens in real time while still having access to the full
  response, iterate over the generator returned by `stream_tokens`.
  Each token is printed as it arrives and also yielded to the caller.
- To collect the full response without manually joining tokens, call
  `stream_full_response`. It internally uses `stream_tokens` and returns
  the accumulated text.
- The `stream_tokens` helper encapsulates the token iteration logic,
  hiding the chunk structure of the underlying streaming API. Callers
  only need to consume the yielded tokens, making it easy to build
  custom streaming workflows or accumulate the full response.

Usage:
    Run the script directly to see a sample streaming response and the
    accumulated full response printed at the end. The `stream_tokens`
    and `stream_full_response` functions can also be imported and used
    in other scripts for custom streaming workflows.
"""

import os
from getpass import getpass
from typing import Iterator, List, Optional

from dotenv import load_dotenv
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

load_dotenv()

if not os.environ.get("OPENAI_API_KEY"):
    os.environ["OPENAI_API_KEY"] = getpass("OpenAI API Key: ")

model = ChatOpenAI(model="gpt-4o-mini", temperature=0)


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
    """Yield text tokens from the model's streaming response while printing them.

    This helper encapsulates the token iteration logic for streaming chat
    models. It consumes the chunk stream from `model.stream(messages)`,
    extracts text tokens using `_extract_token`, and for each token:

    - Prints the token to stdout without a trailing newline, flushing the
      output buffer so the token appears immediately.
    - Yields the token to the caller, allowing the caller to accumulate the
      full response or process tokens as they arrive.

    Non-text chunks (e.g., metadata or empty content) are silently skipped.

    Args:
        model: The chat model instance supporting streaming.
        messages: A list of chat messages (e.g., SystemMessage, HumanMessage).

    Yields:
        Individual text tokens from the model's response, printed as they arrive.
    """
    for chunk in model.stream(messages):
        token = _extract_token(chunk)
        if token is not None:
            print(token, end="", flush=True)
            yield token


def stream_full_response(model, messages: List[BaseMessage]) -> str:
    """Stream a response and return the complete accumulated text.

    This helper consumes the token generator produced by `stream_tokens`
    and joins all yielded tokens into a single string. It is a convenience
    wrapper for callers that need the full response rather than processing
    tokens individually. The tokens are still printed in real time as they
    are generated.

    Args:
        model: The chat model instance supporting streaming.
        messages: A list of chat messages (e.g., SystemMessage, HumanMessage).

    Returns:
        The complete response text as a string.
    """
    return "".join(stream_tokens(model, messages))


def main() -> None:
    """Run a sample streaming interaction and display the full response.

    This function constructs a simple conversation with a system prompt and
    a user request for a poem about streaming data. It streams the response
    using `stream_full_response`, prints the accumulated full response, and
    serves as a demonstration of the streaming API.
    """
    messages = [
        SystemMessage(content="You are a helpful assistant."),
        HumanMessage(content="Write a short poem about streaming data."),
    ]

    print("Streaming response:\n")
    full_response = stream_full_response(model, messages)
    print(f"\nFull response: {full_response}")


if __name__ == "__main__":
    main()
