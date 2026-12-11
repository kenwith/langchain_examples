"""Example 18: Timeout and retry with exponential backoff, jitter, and a reusable call helper."""

import functools
import logging
import random
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
from dataclasses import dataclass
from typing import Optional

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


class RetryableError(Exception):
    """Custom exception for retryable operations."""


def retry_with_exponential_backoff(
    max_retries=5,
    base_delay=0.5,
    max_delay=10.0,
    jitter=0.5,
    timeout=30.0,
    exceptions=(RetryableError,),
):
    """Retry a function with exponential backoff, jitter, and an overall timeout.

    Args:
        max_retries: Maximum number of retries before giving up.
        base_delay: Initial delay before the first retry (seconds).
        max_delay: Maximum delay between retries (seconds).
        jitter: Maximum random additional delay (seconds).
        timeout: Overall timeout for all attempts (seconds).
        exceptions: Tuple of exception classes that should trigger a retry.

    Returns:
        Decorated function.
    """

    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            start_time = time.monotonic()
            attempt = 0

            while True:
                # Check overall timeout before each attempt
                elapsed = time.monotonic() - start_time
                if elapsed >= timeout:
                    raise TimeoutError(
                        f"Operation timed out after {timeout:.2f} seconds"
                    )

                try:
                    return func(*args, **kwargs)
                except exceptions as exc:
                    attempt += 1
                    if attempt > max_retries:
                        logger.error("Giving up after %d attempts", attempt - 1)
                        raise

                    # Exponential backoff with full jitter
                    delay = min(base_delay * (2 ** (attempt - 1)), max_delay)
                    delay = random.uniform(0, delay + jitter)

                    logger.warning(
                        "Attempt %d failed with %s. Retrying in %.2f seconds...",
                        attempt,
                        exc,
                        delay,
                    )
                    time.sleep(delay)

        return wrapper

    return decorator


def retry_with_backoff(
    chain,
    max_retries=5,
    base_delay=0.5,
    max_delay=10.0,
    jitter=0.5,
    timeout=30.0,
    exceptions=(RetryableError,),
):
    """Wrap a chain invocation with retry logic.

    Args:
        chain: A callable representing the chain invocation.
        max_retries: Maximum number of retries before giving up.
        base_delay: Initial delay before the first retry (seconds).
        max_delay: Maximum delay between retries (seconds).
        jitter: Maximum random additional delay (seconds).
        timeout: Overall timeout for all attempts (seconds).
        exceptions: Tuple of exception classes that should trigger a retry.

    Returns:
        A callable that invokes the chain with retry behavior.
    """
    @retry_with_exponential_backoff(
        max_retries=max_retries,
        base_delay=base_delay,
        max_delay=max_delay,
        jitter=jitter,
        timeout=timeout,
        exceptions=exceptions,
    )
    def wrapper(*args, **kwargs):
        return chain(*args, **kwargs)

    return wrapper


@dataclass
class RetryConfig:
    """Configuration for timeout and retry behavior.

    Attributes:
        max_retries: Maximum number of retries before giving up.
        base_delay: Initial delay before the first retry (seconds).
        max_delay: Maximum delay between retries (seconds).
        jitter: Maximum random additional delay (seconds).
        timeout: Overall timeout for all attempts (seconds).
        per_attempt_timeout: Optional timeout for each individual call (seconds).
        exceptions: Tuple of exception classes that should trigger a retry.
    """
    max_retries: int = 5
    base_delay: float = 0.5
    max_delay: float = 10.0
    jitter: float = 0.5
    timeout: float = 30.0
    per_attempt_timeout: Optional[float] = None
    exceptions: tuple = (RetryableError,)


def _call_with_timeout(func, timeout, *args, **kwargs):
    """Call a function with a per-call timeout.

    Args:
        func: The callable to invoke.
        timeout: Maximum time in seconds for the call.
        *args: Positional arguments for the callable.
        **kwargs: Keyword arguments for the callable.

    Returns:
        The result of the callable.

    Raises:
        TimeoutError: If the call exceeds the timeout.
    """
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(func, *args, **kwargs)
        try:
            return future.result(timeout=timeout)
        except FutureTimeoutError:
            raise TimeoutError(f"Call timed out after {timeout:.2f} seconds")


def call_with_retry(model_call, config=None):
    """Wrap a model call with timeout and retry policies.

    Args:
        model_call: A callable representing the model invocation.
        config: A RetryConfig instance. If None, default configuration is used.

    Returns:
        A callable that invokes the model with the configured retry behavior.
    """
    if config is None:
        config = RetryConfig()

    if config.per_attempt_timeout is not None:
        def wrapped_model_call(*args, **kwargs):
            return _call_with_timeout(
                model_call, config.per_attempt_timeout, *args, **kwargs
            )
    else:
        wrapped_model_call = model_call

    exceptions = config.exceptions
    if config.per_attempt_timeout is not None:
        exceptions = exceptions + (TimeoutError,)

    return retry_with_backoff(
        wrapped_model_call,
        max_retries=config.max_retries,
        base_delay=config.base_delay,
        max_delay=config.max_delay,
        jitter=config.jitter,
        timeout=config.timeout,
        exceptions=exceptions,
    )


def operation_that_may_fail(attempt_number):
    """Simulate an operation that fails intermittently."""
    if attempt_number < 3:
        raise RetryableError("Temporary failure")
    return "Success"


@retry_with_exponential_backoff(
    max_retries=5,
    base_delay=0.1,
    max_delay=1.0,
    jitter=0.2,
    timeout=10.0,
)
def flaky_operation():
    """A flaky operation that succeeds after a few attempts."""
    attempt = getattr(flaky_operation, "attempt", 0) + 1
    flaky_operation.attempt = attempt
    logger.info("Executing flaky_operation, attempt %d", attempt)
    return operation_that_may_fail(attempt)


def chain_operation():
    """A simple chain-like operation that fails intermittently."""
    attempt = getattr(chain_operation, "attempt", 0) + 1
    chain_operation.attempt = attempt
    logger.info("Executing chain_operation, attempt %d", attempt)
    return operation_that_may_fail(attempt)


retryable_chain = retry_with_backoff(
    chain_operation,
    max_retries=3,
    base_delay=0.1,
    max_delay=0.5,
    jitter=0.1,
    timeout=5.0,
)


def model_operation():
    """Simulate a model call that may fail or take too long."""
    attempt = getattr(model_operation, "attempt", 0) + 1
    model_operation.attempt = attempt
    logger.info("Executing model_operation, attempt %d", attempt)
    if attempt < 2:
        time.sleep(0.2)
        raise RetryableError("Model temporarily unavailable")
    return "Model response"


def main():
    """Run the example."""
    try:
        result = flaky_operation()
        logger.info("Final result: %s", result)
    except Exception as exc:
        logger.error("Operation failed: %s", exc)

    try:
        result = retryable_chain()
        logger.info("Chain result: %s", result)
    except Exception as exc:
        logger.error("Chain failed: %s", exc)

    model_config = RetryConfig(
        max_retries=3,
        base_delay=0.1,
        max_delay=0.5,
        jitter=0.1,
        timeout=5.0,
        per_attempt_timeout=1.0,
    )
    model_call_with_retry = call_with_retry(model_operation, model_config)
    try:
        result = model_call_with_retry()
        logger.info("Model result: %s", result)
    except Exception as exc:
        logger.error("Model failed: %s", exc)


if __name__ == "__main__":
    main()
