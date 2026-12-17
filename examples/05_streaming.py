import asyncio

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7, streaming=True)


async def async_stream():
    """Yield tokens from the async model as they arrive."""
    async for chunk in llm.astream("Write a haiku about streaming data."):
        yield chunk


async def main():
    print("Async stream:")
    async for chunk in async_stream():
        print(chunk.content, end="", flush=True)
    print()


if __name__ == "__main__":
    asyncio.run(main())
