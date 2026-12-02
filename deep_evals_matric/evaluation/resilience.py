"""Resilience layer for judge-LLM calls: retries, pacing and a circuit breaker.

Judge-based metrics talk to a real LLM provider, and providers fail in
predictable ways: HTTP 429 (rate limited), 5xx (503 "service unavailable"
is the classic), timeouts and dropped connections. Before this layer the
harness retried every failure twice with a short linear delay, which made
provider throttling *worse* (parallel cases retrying in lockstep) and
turned a temporary 503 into a string of failed metrics.

Three mechanisms fix that:

1. :func:`measure_with_resilience` retries a metric measurement with
   exponential backoff + jitter, only for *retryable* failures, and honours
   the provider's ``Retry-After`` header when one is present.
2. :class:`RateLimiter` paces judge calls across the whole run (a minimum
   interval between metric starts and an optional in-flight cap) so the
   harness stays under the provider's rate limit instead of discovering it.
3. :class:`RetryPolicy.circuit_breaker_threshold` lets the runner stop
   calling a judge provider that keeps failing, so one dead provider does
   not drag the whole run (every remaining case would otherwise spend its
   retries against a 503 before being recorded as unscored).

Only provider-side failures are retried. A metric that raises ``ValueError``
(bad input, a bug, an auth failure) fails immediately: retrying cannot fix
it, and hammering the provider with hopeless calls burns quota.
"""

from __future__ import annotations

import asyncio
import logging
import random
import time
from collections.abc import AsyncGenerator, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Final

from deepeval.test_case import LLMTestCase

from .base import AsyncMeasurable, MetricFactory, MetricRunResult, apply_thresholds

__all__ = [
    "RETRYABLE_MESSAGE_MARKERS",
    "RETRYABLE_STATUS_CODES",
    "RateLimiter",
    "RetryPolicy",
    "is_retryable",
    "measure_with_resilience",
    "retry_delay",
    "run_metric_factories",
]

logger = logging.getLogger(__name__)

#: HTTP status codes worth retrying (provider-side, transient failures).
RETRYABLE_STATUS_CODES: Final[frozenset[int]] = frozenset(
    {408, 409, 425, 429, 500, 502, 503, 504, 529}
)

#: Lower-cased message markers treated as retryable when an exception
#: carries no status code (some providers wrap errors in plain Exceptions).
RETRYABLE_MESSAGE_MARKERS: Final[tuple[str, ...]] = (
    "rate limit",
    "ratelimit",
    "too many requests",
    "429",
    "service unavailable",
    "503",
    "bad gateway",
    "502",
    "gateway timeout",
    "504",
    "overloaded",
    "temporarily unavailable",
    "timeout",
    "timed out",
    "connection reset",
    "connection refused",
    "connection aborted",
    "internal server error",
)


@dataclass(frozen=True)
class RetryPolicy:
    """Tuning for judge-metric retries and the judge circuit breaker.

    ``max_retries`` is the total number of *attempts* per metric measurement
    (1 = no retry). ``base_delay`` / ``max_delay`` / ``jitter`` shape the
    exponential backoff; ``retry_after_cap`` bounds an explicit
    ``Retry-After`` wait. ``circuit_breaker_threshold`` is how many
    consecutive cases may produce zero judge scores before the runner
    disables judge metrics for the rest of the run (``0`` disables the
    breaker — the provider is then retried for every case, as before).
    """

    max_retries: int = 3
    base_delay: float = 1.0
    max_delay: float = 20.0
    jitter: float = 0.25
    retry_after_cap: float = 120.0
    circuit_breaker_threshold: int = 3


class RateLimiter:
    """Pacing for judge metric calls, shared by the whole run.

    ``min_interval`` spreads metric *starts* at least that many seconds
    apart (a simple RPM cap: ``60 / interval`` metric calls per minute);
    ``max_in_flight`` additionally bounds concurrently running measurements
    (``0`` = unbounded). Both default off: judge concurrency is then bounded
    only by the case-level semaphore.
    """

    def __init__(self, *, min_interval: float = 0.0, max_in_flight: int = 0) -> None:
        self.min_interval = max(0.0, float(min_interval))
        self.max_in_flight = max(0, int(max_in_flight))
        self._semaphore = (
            asyncio.Semaphore(self.max_in_flight) if self.max_in_flight > 0 else None
        )
        self._start_lock = asyncio.Lock()
        self._last_start = 0.0

    @asynccontextmanager
    async def slot(self) -> AsyncGenerator[None, None]:
        """Acquire one judge-call slot: pace the start, bound the flight."""
        if self._semaphore is not None:
            await self._semaphore.acquire()
        try:
            if self.min_interval > 0.0:
                async with self._start_lock:
                    wait = self._last_start + self.min_interval - time.monotonic()
                    if wait > 0.0:
                        await asyncio.sleep(wait)
                    self._last_start = time.monotonic()
            yield
        finally:
            if self._semaphore is not None:
                self._semaphore.release()


def _status_code_of(exc: Exception) -> int | None:
    """Best-effort HTTP status extraction (httpx / openai-style exceptions)."""
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        return status
    response = getattr(exc, "response", None)
    status = getattr(response, "status_code", None)
    if isinstance(status, int):
        return status
    return None


def is_retryable(exc: Exception) -> bool:
    """True for transient provider failures worth retrying.

    Recognises status codes on httpx/openai-style exceptions (``429`` and
    the ``5xx`` family), timeout and connection errors, and falls back to
    message markers for providers that wrap errors in plain exceptions.
    Anything else (bad input, a bug, an auth failure) is not retried.
    """
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    code = _status_code_of(exc)
    if code is not None:
        return code in RETRYABLE_STATUS_CODES
    message = str(exc).lower()
    return any(marker in message for marker in RETRYABLE_MESSAGE_MARKERS)


def _retry_after_seconds(exc: Exception) -> float | None:
    """Parse ``Retry-After`` (delta-seconds or HTTP-date) from ``exc``."""
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    get = getattr(headers, "get", None)
    raw: object = None
    if callable(get):
        raw = get("retry-after")
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text:
        return None
    try:
        return max(0.0, float(text))
    except ValueError:
        pass
    try:
        when = parsedate_to_datetime(text)
    except (TypeError, ValueError):
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=UTC)
    return max(0.0, (when - datetime.now(UTC)).total_seconds())


def retry_delay(exc: Exception, attempt: int, policy: RetryPolicy) -> float:
    """Seconds to wait before the next attempt (Retry-After or backoff).

    Exponential growth ``base_delay * 2**(attempt-1)`` capped at
    ``max_delay``; when ``jitter`` > 0 the delay is multiplied by a uniform
    factor in ``[1-jitter, 1+jitter]`` so parallel cases do not retry in
    lockstep. An explicit ``Retry-After`` from the provider wins, capped at
    ``retry_after_cap``.
    """
    retry_after = _retry_after_seconds(exc)
    if retry_after is not None:
        return min(retry_after, policy.retry_after_cap)
    delay = policy.base_delay * (2 ** max(0, attempt - 1))
    delay = min(delay, policy.max_delay)
    if policy.jitter > 0.0:
        delay *= random.uniform(1.0 - policy.jitter, 1.0 + policy.jitter)
    return max(0.0, delay)


async def measure_with_resilience(
    metric: AsyncMeasurable,
    test_case: LLMTestCase,
    policy: RetryPolicy,
    limiter: RateLimiter,
) -> float:
    """Measure one metric with pacing and retries; re-raises the last error.

    Non-retryable failures raise immediately; retryable failures back off
    exponentially (honouring ``Retry-After`` when the provider sends it)
    until ``policy.max_retries`` attempts are spent.
    """
    attempts = max(1, policy.max_retries)
    for attempt in range(1, attempts + 1):
        try:
            async with limiter.slot():
                return float(await metric.a_measure(test_case))
        except Exception as exc:
            if attempt >= attempts or not is_retryable(exc):
                raise
            delay = retry_delay(exc, attempt, policy)
            logger.warning(
                "Judge call failed (attempt %d/%d), retrying in %.1fs: %s: %s",
                attempt,
                attempts,
                delay,
                type(exc).__name__,
                exc,
            )
            await asyncio.sleep(delay)
    raise RuntimeError("unreachable: retry loop always returns or raises")


async def run_metric_factories(
    factories: Sequence[tuple[str, MetricFactory]],
    test_case: LLMTestCase,
    policy: RetryPolicy,
    limiter: RateLimiter,
) -> MetricRunResult:
    """Construct and measure every metric, collecting scores and errors.

    A metric that cannot be *constructed* is recorded in ``errors`` and
    counted in ``construct_failures``; when every metric fails to construct,
    the result is ``judge_unavailable`` (misconfiguration, e.g. a missing
    API key) and the runner stops trying for the rest of the run. A metric
    that fails *during* measurement is retried by
    :func:`measure_with_resilience` and recorded as unscored if it still
    fails — it never masquerades as a 0% pass rate.
    """
    result = MetricRunResult(factory_count=len(factories))
    for key, factory in factories:
        try:
            metric = factory()
        except Exception as exc:
            result.errors[key] = f"metric initialization failed: {exc}"
            result.construct_failures += 1
            continue
        try:
            result.scores[key] = await measure_with_resilience(metric, test_case, policy, limiter)
        except Exception as exc:
            logger.warning("Metric %s failed for case %r: %s", key, test_case.input[:60], exc)
            result.errors[key] = str(exc)
    result.pass_fail.update(apply_thresholds(result.scores))
    return result
