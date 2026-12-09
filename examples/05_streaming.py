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
    Each token is a string extracted from the stream chunks.
    """
    for chunk in model.stream(messages):
        token = chunk.content
        if isinstance(token, str) and token:
            yield token


def stream_response(model, messages: List[BaseMessage]) -> str:
    """Stream the model response using a custom callback handler.

    Tokens are printed incrementally via `TokenStreamingHandler`, and the
    complete response is returned after streaming finishes.
    """
    handler = TokenStreamingHandler()
    for _ in model.stream(messages, config={"callbacks": [handler]}):
        pass
    print()  # newline after streaming
    return handler.full_response


def main() -> None:
    messages = [
        SystemMessage(content="You are a helpful assistant."),
        HumanMessage(content="Write a short poem about streaming data."),
    ]

    print("Streaming response:\n")
    full_response = stream_response(model, messages)
    print(f"\nFull response: {full_response}")


if __name__ == "__main__":
    main()
