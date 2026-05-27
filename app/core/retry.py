"""
app/core/retry.py

Async-compatible retry utilities with exponential backoff.

Provides:
- ``async_retry`` decorator: wraps any async function with configurable
  retry logic, backoff, and jitter.
- ``RetryConfig``: data class to express retry policies declaratively.
- ``with_retry``: context-free coroutine wrapper for ad-hoc retries.

Uses tenacity under the hood for battle-tested backoff logic.
"""

from __future__ import annotations

import asyncio
import functools
import random
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, TypeVar

import tenacity
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential_jitter,
)

from app.core.logger import get_logger

logger = get_logger(__name__)

F = TypeVar("F", bound=Callable[..., Any])


# ── Retryable Exception Classes ───────────────────────────────────────────────


class RateLimitError(Exception):
    """Raised when an upstream API returns HTTP 429."""


class TransientError(Exception):
    """Raised for temporary network or server errors worth retrying."""


class LLMTimeoutError(Exception):
    """Raised when an LLM request exceeds the configured timeout."""


RETRYABLE_EXCEPTIONS = (RateLimitError, TransientError, LLMTimeoutError, asyncio.TimeoutError)


# ── Retry Configuration ───────────────────────────────────────────────────────


@dataclass
class RetryConfig:
    """
    Declarative retry policy configuration.

    Attributes:
        max_attempts:   Total number of attempts (including the first call).
        min_wait:       Minimum wait in seconds between attempts.
        max_wait:       Maximum wait in seconds between attempts.
        jitter:         Extra random seconds added to the wait (reduces thundering herd).
        retryable_exceptions: Tuple of exception types that trigger a retry.
    """

    max_attempts: int = 3
    min_wait: float = 1.0
    max_wait: float = 30.0
    jitter: float = 2.0
    retryable_exceptions: tuple[type[Exception], ...] = field(
        default_factory=lambda: RETRYABLE_EXCEPTIONS  # type: ignore[return-value]
    )


# ── Default Policies ──────────────────────────────────────────────────────────

LLM_RETRY_CONFIG = RetryConfig(max_attempts=3, min_wait=2.0, max_wait=60.0, jitter=3.0)
SEARCH_RETRY_CONFIG = RetryConfig(max_attempts=4, min_wait=1.0, max_wait=15.0, jitter=1.0)
DB_RETRY_CONFIG = RetryConfig(max_attempts=3, min_wait=0.5, max_wait=10.0, jitter=0.5)


# ── Decorator ─────────────────────────────────────────────────────────────────


def async_retry(
    config: RetryConfig | None = None,
    on_retry: Callable[..., Any] | None = None,
) -> Callable[[F], F]:
    """
    Decorator factory: wrap an ``async`` function with retry + exponential backoff.

    Args:
        config:   A ``RetryConfig`` instance. Defaults to ``LLM_RETRY_CONFIG``.
        on_retry: Optional async callback invoked on each retry.
                  Signature: ``async def cb(attempt: int, error: Exception, wait_seconds: float) -> None``

    Example::

        @async_retry(LLM_RETRY_CONFIG)
        async def call_llm(...):
            ...
    """
    cfg = config or LLM_RETRY_CONFIG

    def decorator(func: F) -> F:
        @functools.wraps(func)
        async def wrapper(*args: Any, **kwargs: Any) -> Any:
            attempt = 0
            last_exc: Exception | None = None

            while attempt < cfg.max_attempts:
                try:
                    return await func(*args, **kwargs)
                except cfg.retryable_exceptions as exc:  # type: ignore[misc]
                    attempt += 1
                    last_exc = exc

                    if attempt >= cfg.max_attempts:
                        logger.warning(
                            "retry_exhausted",
                            function=func.__qualname__,
                            attempt=attempt,
                            max_attempts=cfg.max_attempts,
                            error=str(exc),
                        )
                        raise

                    # Exponential backoff with full jitter
                    base_wait = min(cfg.min_wait * (2 ** (attempt - 1)), cfg.max_wait)
                    jitter = random.uniform(0, cfg.jitter)
                    wait_seconds = base_wait + jitter

                    logger.info(
                        "retry_scheduled",
                        function=func.__qualname__,
                        attempt=attempt,
                        wait_seconds=round(wait_seconds, 2),
                        error_type=type(exc).__name__,
                    )

                    # Invoke optional callback
                    if on_retry is not None:
                        try:
                            await on_retry(attempt, exc, wait_seconds)
                        except Exception:
                            pass  # Never let the callback crash the retry loop

                    await asyncio.sleep(wait_seconds)

            # Should not reach here; re-raise to satisfy type checker
            raise last_exc  # type: ignore[misc]

        return wrapper  # type: ignore[return-value]

    return decorator


# ── Ad-hoc Retry Wrapper ──────────────────────────────────────────────────────


async def with_retry(
    coro_fn: Callable[..., Any],
    *args: Any,
    config: RetryConfig | None = None,
    **kwargs: Any,
) -> Any:
    """
    Execute an async callable with retry semantics without using the decorator.

    Useful when you cannot annotate the function (e.g., lambdas, closures).

    Args:
        coro_fn: An async callable to execute.
        *args:   Positional arguments forwarded to ``coro_fn``.
        config:  Retry policy. Defaults to ``LLM_RETRY_CONFIG``.
        **kwargs: Keyword arguments forwarded to ``coro_fn``.

    Returns:
        The return value of a successful ``coro_fn`` invocation.
    """

    @async_retry(config)
    async def _inner() -> Any:
        return await coro_fn(*args, **kwargs)

    return await _inner()
