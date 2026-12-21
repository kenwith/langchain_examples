"""Example demonstrating streaming chat responses from OpenAI with LangChain.

This module shows how to stream tokens incrementally using an async LangChain
model, process tokens with a callback handler, and encapsulate the streaming
loop in a reusable helper function.
"""

import asyncio

from dotenv import load_dotenv
from langchain_core.callbacks import BaseCallbackHandler
from langchain_openai import ChatOpenAI

load_dotenv()


class StreamingCallbackHandler(BaseCallbackHandler):
    """Callback handler that prints tokens incrementally as they are generated."""

    def on_llm_new_token(self, token: str, **kwargs) -> None:
        print(token, end="", flush=True)


llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7, streaming=True)


async def async_stream(prompt: str, callbacks=None):
    """Yield tokens from the async model as they arrive.

    The stream also invokes any provided callback handlers for each token,
    allowing custom processing (e.g., incremental printing) without manually
    consuming the yielded chunks.
    """
    async for chunk in llm.astream(
        prompt,
        config={"callbacks": callbacks} if callbacks else None,
    ):
        yield chunk


async def stream_chat_response(prompt: str, callbacks=None) -> str:
    """Stream a chat response and return the full accumulated text.

    This helper encapsulates the streaming loop: it consumes the token stream,
    accumulates the tokens into a complete response, and returns that response
    as a string. Any provided callback handlers are invoked for each token via
    the LangChain callback system.
    """
    full_response = []
    async for chunk in async_stream(prompt, callbacks=callbacks):
        full_response.append(chunk.content)
    return "".join(full_response)


async def main():
    print("Async stream with callback:")
    handler = StreamingCallbackHandler()
    await stream_chat_response(
        "Write a haiku about streaming data.",
        callbacks=[handler],
    )
    print()


if __name__ == "__main__":
    asyncio.run(main())
