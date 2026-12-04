"""
Example: Fallback Chains for Model Errors.

This example demonstrates how to use the `run_with_fallback` helper to
handle errors from a model by trying a sequence of fallback callables.
If the primary model call raises an expected exception (e.g., rate limit,
timeout), the helper catches the error and invokes the next callable in the
chain. This pattern is useful for building robust LLM applications that can
gracefully degrade when a model provider fails.

Fallback model selection:
- Choose fallbacks that are independent from the primary provider, such as
  a different vendor, a local model, a cached response, or a heuristic rule.
- Order fallbacks from most desirable to least desirable. The helper stops
  at the first successful call, so the first fallback should be the one that
  best balances quality and availability.
- The `create_fallback_model` helper can generate simple fallback callables
  with a custom name and response prefix, which is convenient for testing
  and for scenarios where a lightweight response is acceptable.
- If all fallbacks fail, the last expected exception is re-raised.

Provider-specific errors:
When integrating with real model providers, the exception types raised by
the provider should be listed in `expected_exceptions` (and, if transient,
in `transient_exceptions`). For example, the OpenAI SDK raises
`openai.RateLimitError`, `openai.APITimeoutError`, and
`openai.APIConnectionError`. Including provider-specific exceptions ensures
that only known failure modes trigger fallbacks, while unexpected bugs
propagate immediately and are not masked.
"""

import time
from typing import Any, Callable, Sequence


class RateLimitError(Exception):
    """Raised when the model API rate limit is exceeded."""


def call_model(prompt: str) -> str:
    """Simulate a primary model call that sometimes fails."""
    if "test" in prompt:
        raise RateLimitError("Rate limit exceeded")
    return f"Model response to: {prompt}"


def call_fallback(prompt: str) -> str:
    """A simple heuristic fallback that always succeeds."""
    return f"Fallback response to: {prompt}"


def create_fallback_model(model_name: str, response_prefix: str) -> Callable[[str], str]:
    """
    Create a fallback model callable.

    Args:
        model_name: A name for the fallback model, used for identification.
        response_prefix: A prefix to include in the generated response.

    Returns:
        A callable that accepts a prompt and returns a simulated response.
    """
    def fallback_model(prompt: str) -> str:
        return f"{response_prefix} response to: {prompt}"

    fallback_model.__name__ = model_name
    return fallback_model


def run_with_fallback(
    funcs: Sequence[Callable[..., Any]],
    *args: Any,
    retries: int = 2,
    retry_delay: float = 0.5,
    expected_exceptions: tuple[type[Exception], ...] = (RateLimitError,),
    transient_exceptions: tuple[type[Exception], ...] = (RateLimitError,),
    **kwargs: Any,
) -> Any:
    """
    Try each callable in `funcs` in order, retrying on transient errors.

    For each callable, the active fallback is logged before invocation.
    If a callable raises an exception listed in `expected_exceptions`, it is
    considered a fallback-worthy failure. If that exception is also listed in
    `transient_exceptions`, it is retried up to `retries` times with a
    `retry_delay` between attempts. After retries are exhausted, or if a
    non-transient expected exception occurs, the next callable in the sequence
    is tried. Any exception not listed in `expected_exceptions` is re-raised
    immediately.

    Args:
        funcs: A sequence of callables to try.
        *args, **kwargs: Arguments passed to each callable.
        retries: Number of retries for transient errors on each callable.
        retry_delay: Seconds to wait between retries.
        expected_exceptions: Exception types that should trigger fallback.
        transient_exceptions: Subset of `expected_exceptions` that are
            considered transient and eligible for retries.

    Returns:
        The result of the first callable that succeeds.

    Raises:
        The last expected exception if all callables fail.
        Any unexpected exception immediately.
    """
    last_exc: Exception | None = None
    for func in funcs:
        name = getattr(func, "__name__", repr(func))
        for attempt in range(retries + 1):
            if attempt > 0:
                print(f"Retrying {name} (attempt {attempt + 1})...")
            else:
                print(f"Trying {name}...")
            try:
                return func(*args, **kwargs)
            except Exception as exc:
                if not isinstance(exc, expected_exceptions):
                    raise
                last_exc = exc
                if isinstance(exc, transient_exceptions) and attempt < retries:
                    print(f"Transient error: {exc}; retrying in {retry_delay:.2f}s")
                    time.sleep(retry_delay)
                else:
                    print(f"Error: {exc}; trying next fallback...")
                    break
    if last_exc:
        raise last_exc
    raise RuntimeError("No callables provided")


def main() -> None:
    """Run the example fallback chain."""
    prompt = "test query"
    backup_model = create_fallback_model("backup", "Backup")
    result = run_with_fallback(
        [call_model, backup_model, call_fallback],
        prompt,
        retries=2,
        retry_delay=0.2,
    )
    print(result)


if __name__ == "__main__":
    main()
