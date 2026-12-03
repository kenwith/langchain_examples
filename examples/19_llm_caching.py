"""
Example: LLM Caching with Hit/Miss Counting

This example demonstrates how to use LangChain's LLM caching mechanism,
track cache hits and misses with a custom counting cache, and clear the
cache when needed.

Cache scope:
The LLM cache is set globally for the process. Once set via `set_llm_cache`,
all LLM instances share the same cache. Cache entries persist across calls
until explicitly cleared. Clearing the cache removes all entries and resets
hit/miss counters, so subsequent calls behave as cache misses. This example
uses a custom CountingCache to illustrate cache behavior and statistics.

Available cache backends in LangChain:
- InMemoryCache: Stores entries in memory (default if not specified).
- SQLiteCache: Persists cache entries in a SQLite database.
- RedisCache: Uses a Redis server as the cache backend.
- GPTCache: Integrates with the GPTCache library.
- Custom caches: Implement the BaseCache interface (as shown here).

The example uses a custom CountingCache to illustrate how to implement
a cache and track hit/miss statistics. It also shows how to clear the
cache to force new LLM calls.
"""

import os

from langchain.cache import BaseCache, InMemoryCache, set_llm_cache
from langchain.llms import OpenAI


class CountingCache(BaseCache):
    """A cache wrapper that counts cache hits and misses."""

    def __init__(self):
        """Initialize an empty cache and zeroed counters."""
        self._cache = {}
        self.hits = 0
        self.misses = 0

    # LangChain 0.0.x interface
    def lookup(self, prompt: str, llm_string: str):
        """Retrieve a cached result for older LangChain versions."""
        key = (prompt, llm_string)
        if key in self._cache:
            self.hits += 1
            return self._cache[key]
        self.misses += 1
        return None

    def update(self, prompt: str, llm_string: str, return_val):
        """Store a result for older LangChain versions."""
        key = (prompt, llm_string)
        self._cache[key] = return_val

    # LangChain 0.1+ interface
    def get(self, key: str):
        """Retrieve a cached result for newer LangChain versions."""
        if key in self._cache:
            self.hits += 1
            return self._cache[key]
        self.misses += 1
        return None

    def set(self, key: str, value):
        """Store a result for newer LangChain versions."""
        self._cache[key] = value

    def clear(self):
        """Clear all cached entries and reset hit/miss counters."""
        self._cache.clear()
        self.hits = 0
        self.misses = 0


def print_cache_stats(cache: CountingCache):
    """Print cache hit and miss counts."""
    total = cache.hits + cache.misses
    print(f"Cache hits: {cache.hits}")
    print(f"Cache misses: {cache.misses}")
    print(f"Total cache lookups: {total}")
    if total > 0:
        hit_rate = (cache.hits / total) * 100
        print(f"Cache hit rate: {hit_rate:.1f}%")


def clear_cache(cache: CountingCache):
    """Clear the cache contents and reset hit/miss counters.

    This affects the global cache scope: all LLM instances using this
    cache will see an empty cache after this call.
    """
    print("Clearing cache...")
    cache.clear()


def main():
    """Run cached LLM calls and print cache statistics."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("Please set the OPENAI_API_KEY environment variable.")
        return

    # Set up the LLM. The API key is read from the environment.
    llm = OpenAI(
        model_name="text-davinci-003",
        openai_api_key=api_key,
        max_tokens=50,
    )

    # Create a counting cache and set it as the global LLM cache.
    counting_cache = CountingCache()
    set_llm_cache(counting_cache)

    # Guard: clear the cache before each run to ensure a clean state.
    # This prevents any leftover entries from previous executions.
    clear_cache(counting_cache)

    # Run the same prompt multiple times to demonstrate caching.
    prompt = "What is the capital of France?"
    print("First call (should be a cache miss):")
    print(llm(prompt))
    print("\nSecond call (should be a cache hit):")
    print(llm(prompt))

    # Run a different prompt to show another miss.
    other_prompt = "What is the capital of Germany?"
    print("\nThird call (different prompt, should be a cache miss):")
    print(llm(other_prompt))

    # Print cache statistics after the cached LLM calls.
    print("\nCache statistics after cached LLM calls:")
    print_cache_stats(counting_cache)

    # Clear the cache to demonstrate that previously cached prompts
    # will be treated as misses on subsequent calls.
    clear_cache(counting_cache)
    print("\nCache cleared. Statistics now:")
    print_cache_stats(counting_cache)

    print("\nCalling the first prompt again (should be a miss after clearing):")
    print(llm(prompt))
    print("\nCalling it once more (should be a hit):")
    print(llm(prompt))

    print("\nCache statistics after clearing and re-running:")
    print_cache_stats(counting_cache)


if __name__ == "__main__":
    main()
