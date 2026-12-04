# `src/project6_1/core/resilience/` — Async Retry Policy

## Purpose
Provides a centralized asynchronous retry wrapper built on `tenacity` with random exponential backoff and jitter. Retries **only** transient LLM/network errors (`LLMRateLimitError`, `LLMConnectionError`) and immediately propagates permanent errors (auth, invalid request, context length, model unavailable).

## File-by-File Breakdown

### `retry.py`
| Symbol | Signature / Type | Inputs / Outputs | Role |
| :--- | :--- | :--- | :--- |
| `_RETRYABLE` | `tuple[type[LLMError], ...]` | `(LLMRateLimitError, LLMConnectionError)` | Default exception tuple eligible for retries. |
| `_create_retry_decorator()` | `(*, max_attempts=3, base_delay=0.5, max_delay=8.0, retryable=_RETRYABLE) -> tenacity.AsyncRetrying` | Retry configuration; returns `AsyncRetrying` controller. | Uses `stop_after_attempt`, `wait_random_exponential(multiplier=base_delay, max=max_delay, exp_base=2)`, `retry_if_exception_type(retryable)`, and `reraise=True` so callers receive the original `LLMError` instead of `tenacity.RetryError`. |
| `with_retry()` | `async [T](fn: Callable[[], Awaitable[T]], *, max_attempts=3, base_delay=0.5, max_delay=8.0, retryable=_RETRYABLE) -> T` | Zero-argument async thunk + optional tuning; returns `T` or re-raises final error. | Executes `fn()` under the configured `AsyncRetrying` loop. |

> **Distinction from Evaluation Resilience:** Judge-LLM calls inside `deep_evals_matric/` use a separate resilience engine (`deep_evals_matric/evaluation/resilience.py`) that adds `Retry-After` header parsing, global `RateLimiter` RPM pacing, and a per-run circuit breaker.

## Connections & Data Flow
- **Upstream callers:**
  - `domains/infrastructure/llm/base.py` (`BaseLangChainLLM.generate`)
  - `domains/infrastructure/embed/base.py` (`BaseLangChainEmbed.generate_embedding`)
  - `domains/infrastructure/reranker/base.py` (`BaseLangChainReranker.rerank`)
- **Downstream calls:**
  - `tenacity`
  - `core/exceptions/llm.py` (`LLMConnectionError`, `LLMError`, `LLMRateLimitError`)

## How to Run
```bash
# Run retry unit tests
uv run pytest tests/unit/test_retry.py -v
```
