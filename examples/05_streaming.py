import os
from getpass import getpass
from typing import Iterator, List

from dotenv import load_dotenv
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

load_dotenv()

if not os.environ.get("OPENAI_API_KEY"):
    os.environ["OPENAI_API_KEY"] = getpass("OpenAI API Key: ")

model = ChatOpenAI(model="gpt-4o-mini", temperature=0)


def stream_tokens(model, messages: List[BaseMessage]) -> Iterator[str]:
    """Yield text tokens from the model's streaming response."""
    for chunk in model.stream(messages):
        token = chunk.content
        if isinstance(token, str) and token:
            yield token


def stream_response(model, messages: List[BaseMessage]) -> str:
    """Print tokens as they stream and return the full response."""
    full_response = ""
    for chunk in model.stream(messages):
        token = chunk.content
        if isinstance(token, str) and token:
            print(token, end="", flush=True)
            full_response += token
    print()  # newline after streaming
    return full_response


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
