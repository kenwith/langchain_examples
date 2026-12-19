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


async def async_stream(callbacks=None):
    """Yield tokens from the async model as they arrive.

    The stream also invokes any provided callback handlers for each token,
    allowing custom processing (e.g., incremental printing) without manually
    consuming the yielded chunks.
    """
    async for chunk in llm.astream(
        "Write a haiku about streaming data.",
        config={"callbacks": callbacks} if callbacks else None,
    ):
        yield chunk


async def main():
    print("Async stream with callback:")
    handler = StreamingCallbackHandler()
    async for _ in async_stream(callbacks=[handler]):
        # The callback prints each token; the loop merely consumes the stream.
        pass
    print()


if __name__ == "__main__":
    asyncio.run(main())
