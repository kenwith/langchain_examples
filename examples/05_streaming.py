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


def main() -> None:
    messages = [
        SystemMessage(content="You are a helpful assistant."),
        HumanMessage(content="Write a short poem about streaming data."),
    ]

    print("Streaming response:\n")
    for token in stream_tokens(model, messages):
        print(token, end="", flush=True)
    print()


if __name__ == "__main__":
    main()
