"""
Example 10: Async/Await

| # | Example | Description |
|---|---------|-------------|
| 10 | async | Demonstrate concurrent API calls with async/await |

This example shows how to use LangChain's async API to run multiple chat model calls concurrently.

Async patterns:
- `async def` defines a coroutine that can pause at `await` points.
- `await chain.ainvoke(...)` yields control to the event loop while the
  model request is in flight, allowing other tasks to run.
- `asyncio.gather` schedules multiple coroutines concurrently and waits for
  all of them to finish.
- `chain.astream(...)` returns an async iterator that yields chunks as they
  are generated, enabling streaming responses.
- To print results in completion order, attach a done callback to each task
  before passing the tasks to `asyncio.gather`. The callback runs as soon as
  that task finishes, so output appears in the order requests complete.

Concurrency pattern:
- Create an `asyncio.Semaphore` to cap the number of simultaneous requests.
- For each prompt, create an `asyncio.Task` with `asyncio.create_task`
  wrapping the `ask_model` coroutine. The task starts running as soon as the
  event loop gets a chance.
- Optionally attach a done callback to each task to handle results in
  completion order.
- Pass all tasks to `asyncio.gather(..., return_exceptions=True)` so the
  event loop continues even if one task fails, and exceptions are returned
  in the result list.
- The `async def async_main()` coroutine is the entry point. It is executed
  by `asyncio.run(async_main())`, which creates the event loop, runs the
  coroutine, and closes the loop.

Async best practices:
- Prefer `ainvoke` over the legacy `arun` for new code. `ainvoke` is the
  standard async interface for LangChain runnables and chains.
- Use `asyncio.Semaphore` to limit concurrency and avoid overwhelming the
  API or hitting rate limits. Pass a semaphore to each task and acquire it
  before making the network call.
- Use `asyncio.gather(..., return_exceptions=True)` to let the event loop
  continue even if some tasks fail. Exceptions are returned alongside
  successful results instead of being raised immediately.
- Set timeouts on the underlying model calls to prevent a single slow
  request from hanging the whole program. Use `asyncio.wait_for` or pass a
  timeout to the model client.
- Do not call blocking I/O or synchronous LangChain methods inside a
  coroutine; use the async versions (`ainvoke`, `astream`, etc.) so the
  event loop stays responsive.
- When streaming, iterate over `astream` and extract the output text from
  each chunk. The exact chunk format depends on the chain type.

Concurrency limits:
- `asyncio.gather` starts all tasks at once. With many prompts, this can
  overwhelm the API or hit rate limits. In production, use an
  `asyncio.Semaphore` to cap the number of concurrent requests.

Resilience:
- Using `asyncio.gather(..., return_exceptions=True)` lets the event loop
  continue even if some tasks fail, returning exceptions alongside successful
  results. This is demonstrated by the `run_concurrently` helper.
- The `run_concurrently` helper also accepts an `on_result` callback so that
  successful results can be printed immediately as each task completes,
  rather than waiting for all calls to finish.
- After `run_concurrently` returns, the caller can inspect the list of
  `(prompt, result)` tuples to report per-task failures explicitly.
"""

import asyncio
import os
import time

from langchain.chains import LLMChain
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate


def get_model():
    """Initialize a chat model using environment variables.

    Raises:
        ValueError: If the provider requires a credential environment variable
            that is not set.
        RuntimeError: If the model cannot be initialized for another reason.
    """
    model_name = os.getenv("MODEL", "gpt-4o-mini")
    model_provider = os.getenv("MODEL_PROVIDER", "openai")

    credential_env_vars = {
        "openai": "OPENAI_API_KEY",
        "anthropic": "ANTHROPIC_API_KEY",
        "google_genai": "GOOGLE_API_KEY",
        "google_vertexai": "GOOGLE_APPLICATION_CREDENTIALS",
        "azure_openai": "AZURE_OPENAI_API_KEY",
        "mistralai": "MISTRAL_API_KEY",
        "groq": "GROQ_API_KEY",
        "together": "TOGETHER_API_KEY",
    }

    credential_var = credential_env_vars.get(model_provider)
    if credential_var and not os.getenv(credential_var):
        raise ValueError(
            f"Missing credential for model provider '{model_provider}'. "
            f"The {credential_var} environment variable must be set."
        )

    try:
        return init_chat_model(model_name, model_provider=model_provider)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to initialize chat model '{model_name}' with provider "
            f"'{model_provider}'. Verify the model name and provider credentials."
        ) from exc


def get_chain():
    """Initialize a chat model and wrap it in a simple prompt chain."""
    model = get_model()
    prompt = ChatPromptTemplate.from_template("Answer this question: {input}")
    return LLMChain(prompt=prompt, llm=model)


async def ask_model(chain, prompt: str, semaphore: asyncio.Semaphore | None = None) -> str:
    """Send a single prompt to the chain and return the response text.

    The `await` inside `chain.ainvoke` lets the event loop run other tasks
    while the network request is in progress. If a semaphore is provided,
    the request is limited by the semaphore to cap concurrency.
    """
    if semaphore is not None:
        async with semaphore:
            response = await chain.ainvoke({"input": prompt})
    else:
        response = await chain.ainvoke({"input": prompt})
    return response["output"].strip()


async def run_concurrently(
    chain,
    prompts: list[str],
    semaphore: asyncio.Semaphore | None = None,
    on_result=None,
) -> list[tuple[str, str | Exception]]:
    """Run multiple prompts concurrently, returning a list of (prompt, result) tuples.

    Uses `asyncio.gather(..., return_exceptions=True)` directly, so that a
    single failure doesn't cancel the other tasks. Each tuple's second element
    is either the response string or an exception instance.

    If `on_result` is provided, it is called with the prompt and the
    completed task as soon as each task finishes, allowing successful
    results to be printed in completion order.
    """
    tasks = []
    for prompt in prompts:
        # Each prompt is independent, so the tasks can be scheduled concurrently.
        task = asyncio.create_task(ask_model(chain, prompt, semaphore))
        if on_result is not None:
            task.add_done_callback(
                lambda t, p=prompt: on_result(p, t)
            )
        tasks.append(task)

    # Pass all tasks to asyncio.gather. return_exceptions=True lets the
    # event loop continue even if some tasks fail. Results are returned in
    # the same order as the tasks, regardless of completion order.
    results = await asyncio.gather(*tasks, return_exceptions=True)
    return list(zip(prompts, results))


async def async_main() -> None:
    """Async entry point: run prompts concurrently and demonstrate streaming."""
    prompts = [
        "What is LangChain?",
        "What is an async function?",
        "What is the capital of France?",
    ]

    try:
        chain = get_chain()
    except (ValueError, RuntimeError) as exc:
        print(f"Configuration error: {exc}")
        return

    # Limit to 3 concurrent requests to avoid overwhelming the API.
    semaphore = asyncio.Semaphore(3)

    def print_result(prompt: str, task: asyncio.Task) -> None:
        """Print a successful result as soon as its task completes."""
        try:
            result = task.result()
            print(f"Prompt: {prompt}")
            print(f"Response: {result}")
            print()
        except Exception:
            # Failures are reported after gather returns, using the
            # (prompt, result) tuples from run_concurrently.
            pass

    start = time.perf_counter()
    results = await run_concurrently(chain, prompts, semaphore, on_result=print_result)
    elapsed = time.perf_counter() - start
    print(f"Concurrent calls completed in {elapsed:.2f} seconds\n")

    # Report per-task failures from the returned results.
    failed = [(prompt, result) for prompt, result in results if isinstance(result, Exception)]
    if failed:
        print(f"{len(failed)} of {len(prompts)} prompts failed:")
        for prompt, error in failed:
            print(f"  - {prompt}: {error}")
        print()
    else:
        print("All prompts succeeded.\n")

    # Demonstrate streaming with astream
    print("Streaming response for 'Explain async/await in one sentence':")
    async for chunk in chain.astream({"input": "Explain async/await in one sentence"}):
        # For LLMChain, each chunk is a dict with an "output" key.
        if isinstance(chunk, dict):
            text = chunk.get("output", "")
        else:
            text = str(chunk)
        print(text, end="", flush=True)
    print()


def main() -> None:
    """Synchronous wrapper that runs the async entry point."""
    asyncio.run(async_main())


if __name__ == "__main__":
    # The entire async workflow is wrapped in the async_main coroutine and
    # executed by asyncio.run from the synchronous main() wrapper, which
    # manages the event loop lifecycle.
    main()
