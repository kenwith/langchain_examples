"""
Example 122: Async Ollama LLM Caching

This example demonstrates cached asynchronous Ollama calls using ainvoke and
asyncio.run. It is the async counterpart to example 121.

| Header      | Value                                                        |
|-------------|--------------------------------------------------------------|
| Example     | 122                                                          |
| Title       | Async Ollama LLM Caching                                     |
| Description | Cached async calls to Ollama using ainvoke and asyncio.run   |
| Provider    | Ollama                                                       |
| Model       | llama3.2 (configurable via OLLAMA_MODEL)                     |
| Cache       | InMemoryCache                                                |
"""

import asyncio
import os
import time

from langchain.chat_models import init_chat_model
from langchain.globals import set_llm_cache
from langchain_core.caches import InMemoryCache


async def invoke_with_timing(llm, prompt):
    """Invoke the model asynchronously and return the response and elapsed time."""
    start = time.perf_counter()
    response = await llm.ainvoke(prompt)
    elapsed = time.perf_counter() - start
    return response, elapsed


async def demonstrate_cached_async_calls():
    """Run a cached async Ollama call demonstration."""
    set_llm_cache(InMemoryCache())

    llm = init_chat_model(
        model=os.getenv("OLLAMA_MODEL", "llama3.2"),
        provider="ollama",
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
    )

    prompt = "Explain the concept of caching in one sentence."

    print("First call (not cached):")
    response1, elapsed1 = await invoke_with_timing(llm, prompt)
    print(f"Response: {response1.content}")
    print(f"Time: {elapsed1:.2f}s\n")

    print("Second call (cached):")
    response2, elapsed2 = await invoke_with_timing(llm, prompt)
    print(f"Response: {response2.content}")
    print(f"Time: {elapsed2:.2f}s\n")

    print("If the second call was faster, the cache is working.")


if __name__ == "__main__":
    asyncio.run(demonstrate_cached_async_calls())
