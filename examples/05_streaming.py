"""Example demonstrating streaming responses from OpenAI using LangChain.

This example shows how to stream tokens from a chat model using the
`stream_tokens` helper, which yields tokens as they arrive and prints
them incrementally to stdout. This allows real-time display while still
allowing the caller to collect the full response.

The module also provides `stream_full_response`, which consumes the token
stream and returns the complete response as a single string. This helper
is useful when the caller only needs the final result and does not require
custom per-token processing.

For integration with LangChain's callback system, the module defines
`TokenStreamingHandler`, a reusable callback handler that streams tokens
to stdout and accumulates them in its `text` attribute. This handler can
be attached to any chat model invocation using the `callbacks` config
option, making it suitable for workflows that use `invoke` or `stream`
without manually iterating over chunks.

The script requires an OpenAI API key, which can be provided via the
`OPENAI_API_KEY` environment variable or entered interactively when the
script is run. The model used is `gpt-4o-mini` with a temperature of 0
and streaming enabled.

Observing streamed tokens:
- To display tokens in real time while still having access to the full
  response, iterate over the generator returned by `stream_tokens`.
  Each token is printed as it arrives and also yielded to the caller.
- To collect the full response without manually joining tokens, call
  `stream_full_response`. It internally uses `stream_tokens` and returns
  the accumulated text.
- To use the callback handler, create a `TokenStreamingHandler` instance
  and pass it in the `callbacks` config when invoking the model. After
  the call completes, the full response is available in `handler.text`.
- The `stream_tokens` helper encapsulates the token iteration logic,
  hiding the chunk structure of the underlying streaming API. Callers
  only need to consume the yielded tokens, making it easy to build
  custom streaming workflows or accumulate the full response.

Usage:
    Run the script directly to see a sample streaming response and the
    accumulated full response printed at the end. The `stream_tokens`,
    `stream_full_response`, and `TokenStreamingHandler` can also be
    imported and used in other scripts for custom streaming workflows.
"""

import os
from getpass import getpass
from typing import Iterator, List, Optional

from dotenv import load_dotenv
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

load_dotenv()

if not os.environ.get("OPENAI_API_KEY"):
    os.environ["OPENAI_API_KEY"] = getpass("OpenAI API Key: ")

model = ChatOpenAI(model="gpt-4o-mini", temperature=0, streaming=True)


class TokenStreamingHandler(BaseCallbackHandler):
    """Callback handler that streams tokens to stdout and accumulates them.

    This handler can be attached to any LangChain chat model invocation via
    the `callbacks` config option. It receives token-level updates through
    `on_llm_new_token`, prints each token as it arrives, and stores the
    accumulated text in the `text` attribute for later retrieval.

    The handler is reusable across multiple invocations. Call `reset()`
    before starting a new response if the previous accumulated text should
    not be carried over.

    Example:
        handler = TokenStreamingHandler()
        model.invoke(messages, config={"callbacks": [handler]})
        print(handler.text)
    """

    def __init__(self) -> None:
        self.text = ""

    def reset(self) -> None:
        """Clear the accumulated text."""
        self.text = ""

    def on_llm_new_token(self, token: str, **kwargs) -> None:
        """Print a newly generated token and append it to the accumulated text.

        Args:
            token: The generated token string.
            **kwargs: Additional callback context (unused).
        """
        self.text += token
        print(token, end="", flush=True)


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
    """Run sample streaming interactions and display the full responses.

    This function constructs a simple conversation with a system prompt and
    a user request for a poem about streaming data. It first streams the
    response using `stream_full_response`, prints the accumulated full
    response, and then demonstrates the `TokenStreamingHandler` callback
    handler with the same conversation.
    """
    messages = [
        SystemMessage(content="You are a helpful assistant."),
        HumanMessage(content="Write a short poem about streaming data."),
    ]

    print("Streaming response (stream_full_response):\n")
    full_response = stream_full_response(model, messages)
    print(f"\nFull response: {full_response}")

    print("\n\nStreaming response (TokenStreamingHandler):\n")
    handler = TokenStreamingHandler()
    model.invoke(messages, config={"callbacks": [handler]})
    print(f"\nFull response from handler: {handler.text}")


if __name__ == "__main__":
    main()
