"""Bounded retry execution with exponential backoff and jitter."""

from __future__ import annotations

import random
import time
from collections.abc import Callable

from backend.generation.models import (
    ProviderAuthenticationError,
    ProviderRateLimitError,
    ProviderTimeoutError,
    RetryPolicy,
)

_DEFAULT_RETRYABLE = (ProviderRateLimitError, ProviderTimeoutError, ConnectionError, TimeoutError)


def execute_with_retry[T](
    fn: Callable[[], T],
    *,
    policy: RetryPolicy | None = None,
    retryable_exceptions: tuple[type[BaseException], ...] = _DEFAULT_RETRYABLE,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[T, int]:
    """Execute `fn` under `policy`, returning (result, retry_count).

    Authentication errors are never retried.
    """
    cfg = policy if policy is not None else RetryPolicy()
    rng = random.Random(cfg.seed)
    attempts = 0

    while True:
        try:
            return fn(), attempts
        except ProviderAuthenticationError:
            raise
        except retryable_exceptions:
            if attempts >= cfg.max_retries:
                raise
            raw_delay = min(cfg.max_delay_seconds, cfg.base_delay_seconds * (2**attempts))
            jitter = raw_delay * cfg.jitter_ratio * rng.uniform(-1.0, 1.0)
            delay = max(0.0, raw_delay + jitter)
            attempts += 1
            if delay > 0.0:
                sleep_fn(delay)
