"""Batch inference example using LangChain.

This module shows how to run batch inference with LangChain in a
provider-agnostic way. The core function, `_run_batch_core`, relies only on the
asynchronous interface of `LLMChain`, so the same batch logic can be used
with any LangChain-compatible LLM, whether from OpenAI, Anthropic, Hugging
Face, or another provider. This includes chat models created via
`init_chat_model` from `langchain.chat_models`, as long as the resulting
model is wrapped in an `LLMChain` that supports async `arun`.

Batch execution is performed concurrently using `asyncio.gather`. Prompts are
processed in batches of configurable size (`batch_size`), with each batch
running its prompts concurrently. An optional semaphore (`max_concurrency`)
limits the total number of prompts in flight across all batches, and an
optional progress callback reports completion after each batch.

The public `process_batch` helper exposes the raw batch execution and returns
a list of result dictionaries, including success flags and error messages.
`run_batch` wraps `process_batch` and formats the results into a single
human-readable string. `batch_generate` wraps `process_batch` and returns a
flat list of generated responses. `batch_prompt` accepts an LLM and a prompt
template directly, constructs an `LLMChain` internally, and then delegates to
`batch_generate`.

The module also includes formatting helpers to present batch results in a
uniform way, covering both success and error cases, and helper functions
`print_batch_results` and `display_batch_results` for clean, human-readable
output.

A generic chunked processing helper, `process_in_chunks`, is also provided.
It processes any list of items in chunks using an async callable, with
configurable chunk size, concurrency limit, and progress callback. This
helper is used internally by `_run_batch_core` and can be reused for other
batch processing tasks.

Usage notes:
- `_run_batch_core` is the core async batch processor. It accepts any `LLMChain`
  with async `arun` support and returns a list of result dictionaries.
- `process_batch` is a public wrapper around `_run_batch_core` that returns the
  same list of result dictionaries.
- `run_batch` is a higher-level helper that wraps `process_batch` and formats
  the results into a single string.
- `batch_generate` wraps `process_batch` and returns a flat list of strings.
- `batch_prompt` further simplifies setup by accepting an `LLM` and a
  `PromptTemplate` directly, constructing an `LLMChain` internally.
- `process_in_chunks` is a generic chunked processing helper for any async
  function.
- Formatting helpers (`format_batch_results`, `print_batch_results`,
  `display_batch_results`) are provided for consistent output.
- The `main` function demonstrates a typical usage pattern.
"""

import asyncio
from typing import Any, Awaitable, Callable, Dict, List, Optional, Union

from langchain.chains import LLMChain
from langchain.llms import OpenAI
from langchain.llms.base import BaseLLM
from langchain.prompts import PromptTemplate

BatchResult = Dict[str, Union[str, bool]]
ProgressCallback = Callable[[int, int], None]


async def process_in_chunks(
    items: List[Any],
    chunk_size: int,
    process_func: Callable[[Any], Awaitable[Any]],
    max_concurrency: Optional[int] = None,
    progress_callback: Optional[ProgressCallback] = None,
) -> List[Any]:
    """Process a list of items in chunks using an async function.

    This generic helper processes items in chunks of `chunk_size`, running
    each chunk concurrently with `asyncio.gather`. An optional semaphore
    (`max_concurrency`) limits the total number of items in flight across all
    chunks. The `progress_callback` is invoked after each chunk with the
    number of completed items and the total number of items.

    Args:
        items: A list of items to process.
        chunk_size: Maximum number of items to process concurrently per chunk.
            Must be a positive integer. If larger than the total number of items,
            it is reduced to the total number and a warning is printed.
        process_func: An async callable that takes a single item and returns a
            result. The result can be any type.
        max_concurrency: Maximum number of items processed concurrently across
            all chunks. If None or non-positive, no limit is applied. Must be a
            positive integer if provided.
        progress_callback: An optional callback invoked after each chunk with
            the number of completed items and the total number of items.
            If not provided, a default progress counter is used.

    Returns:
        A list of results, one per item, in the same order as the input.

    Raises:
        ValueError: If `items` is None, `chunk_size` is not a positive integer,
            or `max_concurrency` is not a positive integer when provided.
    """
    if items is None:
        raise ValueError("items cannot be None")

    if not isinstance(chunk_size, int) or isinstance(chunk_size, bool) or chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")

    if max_concurrency is not None:
        if not isinstance(max_concurrency, int) or isinstance(max_concurrency, bool) or max_concurrency <= 0:
            raise ValueError("max_concurrency must be a positive integer when provided")

    total = len(items)
    if total == 0:
        return []

    # Validate chunk size against total items
    effective_chunk_size = chunk_size
    if chunk_size > total:
        print(f"Warning: chunk_size ({chunk_size}) exceeds total items ({total}); using {total} instead.")
        effective_chunk_size = total

    print(f"Processing {total} items with chunk size {effective_chunk_size}.")

    # Create a semaphore to limit overall concurrency
    if max_concurrency is not None and max_concurrency > 0:
        semaphore = asyncio.Semaphore(max_concurrency)
    else:
        semaphore = None

    # Use a default progress counter if none is provided
    if progress_callback is None:
        progress_callback = show_progress

    async def process_item(item: Any) -> Any:
        if semaphore is not None:
            async with semaphore:
                return await process_func(item)
        else:
            return await process_func(item)

    results: List[Any] = []
    for start in range(0, total, effective_chunk_size):
        chunk = items[start:start + effective_chunk_size]
        chunk_results = await asyncio.gather(*(process_item(item) for item in chunk))
        results.extend(chunk_results)
        progress_callback(len(results), total)

    print(f"Completed {total} items.")
    return results


async def _run_batch_core(
    prompts: List[str],
    llm_chain: LLMChain,
    batch_size: int = 2,
    max_concurrency: Optional[int] = None,
    progress_callback: Optional[ProgressCallback] = None,
) -> List[BatchResult]:
    """Process multiple inputs in batches using asyncio.

    This function is model-agnostic and works with any `LLMChain` that
    supports async `arun`, including chains built from chat models created
    with `init_chat_model` from `langchain.chat_models`. The batch logic
    remains identical regardless of the underlying model provider.

    Prompts are processed in batches of `batch_size`. Each batch is executed
    concurrently using `asyncio.gather`. If `max_concurrency` is provided, an
    `asyncio.Semaphore` limits the total number of prompts in flight across
    all batches. After each batch, the `progress_callback` is invoked.

    This function delegates to `process_in_chunks` with a prompt-specific
    processing function that catches exceptions and returns result dictionaries.

    Args:
        prompts: A list of prompt strings to process.
        llm_chain: An LLMChain instance with async support.
        batch_size: Maximum number of prompts to process concurrently per batch.
            Must be a positive integer. If larger than the total number of prompts,
            it is reduced to the total number and a warning is printed.
        max_concurrency: Maximum number of prompts processed concurrently across
            all batches. If None or non-positive, no limit is applied. Must be a
            positive integer if provided.
        progress_callback: An optional callback invoked after each batch with
            the number of completed prompts and the total number of prompts.
            If not provided, a default progress counter is used.

    Returns:
        A list of dictionaries, each containing the prompt, result or error,
        and a success flag.

    Raises:
        ValueError: If `prompts` is None, `batch_size` is not a positive integer,
            or `max_concurrency` is not a positive integer when provided.
    """
    if prompts is None:
        raise ValueError("prompts cannot be None")

    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")

    if max_concurrency is not None:
        if not isinstance(max_concurrency, int) or isinstance(max_concurrency, bool) or max_concurrency <= 0:
            raise ValueError("max_concurrency must be a positive integer when provided")

    async def process_prompt(prompt: str) -> BatchResult:
        try:
            result = await llm_chain.arun(prompt)
            return {"prompt": prompt, "result": result, "success": True}
        except Exception as e:
            return {"prompt": prompt, "error": str(e), "success": False}

    return await process_in_chunks(
        prompts,
        batch_size,
        process_prompt,
        max_concurrency=max_concurrency,
        progress_callback=progress_callback,
    )


async def process_batch(
    prompts: List[str],
    llm_chain: LLMChain,
    batch_size: int = 2,
    max_concurrency: Optional[int] = None,
    progress_callback: Optional[ProgressCallback] = None,
) -> List[BatchResult]:
    """Process a list of prompts concurrently using an LLMChain.

    This public helper wraps `_run_batch_core` and returns the raw batch
    results. Prompts are processed in batches of `batch_size`; each batch is
    executed concurrently with `asyncio.gather`. The optional
    `max_concurrency` parameter limits the total number of prompts in flight
    across all batches using an `asyncio.Semaphore`. After each batch, the
    `progress_callback` is invoked with the number of completed prompts and
    the total number of prompts.

    Args:
        prompts: A list of prompt strings to process.
        llm_chain: An LLMChain instance with async support.
        batch_size: Maximum number of prompts to process concurrently per batch.
            Must be a positive integer. If larger than the total number of prompts,
            it is reduced to the total number and a warning is printed.
        max_concurrency: Maximum number of prompts processed concurrently across
            all batches. If None or non-positive, no limit is applied. Must be a
            positive integer if provided.
        progress_callback: An optional callback invoked after each batch with
            the number of completed prompts and the total number of prompts.
            If not provided, a default progress counter is used.

    Returns:
        A list of dictionaries, each containing the prompt, result or error,
        and a success flag.

    Raises:
        ValueError: If `prompts` is None, `batch_size` is not a positive integer,
            or `max_concurrency` is not a positive integer when provided.
    """
    return await _run_batch_core(
        prompts,
        llm_chain,
        batch_size=batch_size,
        max_concurrency=max_concurrency,
        progress_callback=progress_callback,
    )


async def run_batch(
    prompts: List[str],
    llm_chain: LLMChain,
    batch_size: int = 2,
    max_concurrency: Optional[int] = None,
    progress_callback: Optional[ProgressCallback] = None,
) -> str:
    """Process multiple prompts concurrently and return formatted results.

    This helper wraps `process_batch` and formats the resulting list of
    result dictionaries into a single human-readable string. Prompts are
    processed in batches of `batch_size`; each batch runs concurrently via
    `asyncio.gather`. The optional `max_concurrency` parameter limits the
    total number of prompts in flight across all batches. The output is
    formatted with numbering and success/error indicators.

    Args:
        prompts: A list of prompt strings to process.
        llm_chain: An LLMChain instance with async support.
        batch_size: Maximum number of prompts to process concurrently per batch.
        max_concurrency: Maximum number of prompts processed concurrently across
            all batches.
        progress_callback: An optional callback invoked after each batch.

    Returns:
        A formatted string containing the batch results.

    Raises:
        ValueError: If `prompts` is None, `batch_size` is not a positive integer,
            or `max_concurrency` is not a positive integer when provided.
    """
    results = await process_batch(
        prompts,
        llm_chain,
        batch_size=batch_size,
        max_concurrency=max_concurrency,
        progress_callback=progress_callback,
    )
    return format_batch_results(results)


async def batch_generate(
    prompts: List[str],
    llm_chain: LLMChain,
    batch_size: int = 2,
    max_concurrency: Optional[int] = None,
) -> List[str]:
    """Generate responses for a list of prompts using batch inference.

    This convenience wrapper around `process_batch` returns a flat list of
    generated responses, one per prompt. If a prompt fails, the corresponding
    entry contains the error message. Prompts are processed in batches of
    `batch_size`; each batch runs concurrently via `asyncio.gather`.

    Args:
        prompts: A list of prompt strings to process.
        llm_chain: An LLMChain instance with async support.
        batch_size: Maximum number of prompts to process concurrently per batch.
        max_concurrency: Maximum number of prompts processed concurrently across
            all batches.

    Returns:
        A list of generated responses, one per prompt. Failed prompts are
        represented by their error message.

    Raises:
        ValueError: If `prompts` is None or `batch_size` is not a positive integer.
    """
    results = await process_batch(
        prompts,
        llm_chain,
        batch_size=batch_size,
        max_concurrency=max_concurrency,
    )
    return [
        res.get("result") if res.get("success") else res.get("error", "Unknown error")
        for res in results
    ]


async def batch_prompt(
    prompts: List[str],
    llm: Optional[BaseLLM] = None,
    prompt_template: Optional[PromptTemplate] = None,
    llm_chain: Optional[LLMChain] = None,
    batch_size: int = 2,
    max_concurrency: Optional[int] = None,
) -> List[str]:
    """Generate responses for a list of prompts using a prompt template and LLM.

    This helper accepts either an existing `LLMChain` or an `LLM` and a
    `PromptTemplate`. If an `LLMChain` is provided, it is used directly.
    Otherwise, both `llm` and `prompt_template` must be provided to construct
    an `LLMChain`. The function then delegates to `batch_generate`.

    Args:
        prompts: A list of prompt strings to process.
        llm: An LLM instance (e.g., OpenAI, Hugging Face) used to construct an
            `LLMChain` when `llm_chain` is not provided.
        prompt_template: A `PromptTemplate` used to construct an `LLMChain` when
            `llm_chain` is not provided.
        llm_chain: An existing `LLMChain` with async support. If provided, `llm`
            and `prompt_template` are ignored.
        batch_size: Maximum number of prompts to process concurrently per batch.
        max_concurrency: Maximum number of prompts processed concurrently across
            all batches.

    Returns:
        A list of generated responses, one per prompt. Failed prompts are
        represented by their error message.

    Raises:
        ValueError: If neither `llm_chain` nor both `llm` and `prompt_template`
            are provided, or if `prompts` is None or `batch_size` is not a
            positive integer.
    """
    if llm_chain is None:
        if llm is None or prompt_template is None:
            raise ValueError("Either llm_chain or both llm and prompt_template must be provided")
        llm_chain = LLMChain(llm=llm, prompt=prompt_template)
    return await batch_generate(
        prompts,
        llm_chain,
        batch_size=batch_size,
        max_concurrency=max_concurrency,
    )


def _format_batch_results(results: List[BatchResult]) -> str:
    """Format batch inference results into a consistent string.

    Args:
        results: A list of result dictionaries from _run_batch_core.

    Returns:
        A formatted string with one numbered entry per result.
    """
    lines: List[str] = []
    for idx, res in enumerate(results, start=1):
        if res.get("success"):
            lines.append(f"{idx}. Prompt: {res['prompt']}\n   Result: {res['result']}")
        else:
            lines.append(f"{idx}. Prompt: {res['prompt']}\n   Error: {res['error']}")
    return "\n".join(lines)


def format_batch_results(results: List[BatchResult]) -> str:
    """Format batch inference results into a consistent string.

    This is a public wrapper around the internal `_format_batch_results`
    helper.

    Args:
        results: A list of result dictionaries from _run_batch_core.

    Returns:
        A formatted string with one numbered entry per result.
    """
    return _format_batch_results(results)


def print_batch_results(results: List[BatchResult]) -> None:
    """Print batch inference results in a clean, numbered format.

    This helper prints only the formatted results, without an additional
    header or summary. For a complete report with a header and a summary,
    use `display_batch_results`.

    Args:
        results: A list of result dictionaries from _run_batch_core.
    """
    print(format_batch_results(results))


def display_batch_results(results: List[BatchResult]) -> None:
    """Display batch inference results in a clean, human-readable format.

    This function prints a header, each result (or error), and a summary
    of successful and failed prompts.

    Args:
        results: A list of result dictionaries from _run_batch_core.
    """
    print("Batch Inference Results")
    print("=======================")
    print_batch_results(results)
    successes = sum(1 for r in results if r.get("success"))
    failures = len(results) - successes
    print(f"\nSummary: {successes} succeeded, {failures} failed out of {len(results)} total.")


def show_progress(completed: int, total: int) -> None:
    """Print batch processing progress.

    Args:
        completed: The number of prompts completed so far.
        total: The total number of prompts to process.
    """
    percentage = (completed / total) * 100 if total > 0 else 0
    print(f"Progress: {completed}/{total} ({percentage:.0f}%)")


async def main() -> None:
    """Run a sample batch inference."""
    llm: BaseLLM = OpenAI(temperature=0)
    prompt_template: PromptTemplate = PromptTemplate.from_template("Question: {question}\nAnswer:")
    llm_chain: LLMChain = LLMChain(llm=llm, prompt=prompt_template)

    prompts: List[str] = [
        "What is the capital of France?",
        "Explain quantum computing in one sentence.",
    ]
    responses: List[str] = await batch_generate(
        prompts,
        llm_chain,
        batch_size=1,
        max_concurrency=2,
    )
    for prompt, response in zip(prompts, responses):
        print(f"Prompt: {prompt}\nResponse: {response}\n")


if __name__ == "__main__":
    asyncio.run(main())
