# `deep_evals_matric/evaluation/` — Modular Stage Engine & Judge Resilience

## Purpose
Decomposes per-case RAG evaluation into four independently testable stages (`retrieval`, `generator`, `security`, `latency`), unified under the `EvalStage` protocol and composed by `Evaluator`. Centralizes judge-LLM fault tolerance (selective retries on 429/5xx/timeouts, exponential backoff + jitter, `Retry-After` parsing, global `RateLimiter` pacing, preflight checks, and a consecutive-failure circuit breaker) in `resilience.py`.

## File-by-File Breakdown

| File | Key Symbols | Inputs / Outputs | Role |
| :--- | :--- | :--- | :--- |
| `__init__.py` | Re-exports all stage classes, contracts, resilience helpers, `Evaluator`, `build_stages`, `STAGE_NAMES` | Subpackage facade | Public import surface for the stage engine. |
| `base.py` | `LATENCY_KEY = "latency"`, `RETRIEVAL_KEYWORD_KEY = "retrieval_keyword"`, `LOWER_IS_BETTER = frozenset({"latency"})`, `AsyncMeasurable` (`Protocol`), `MetricFactory`, `MetricRunResult` (`.judge_unavailable`, `.measured`), `EvalStage` (`Protocol`), `passes_threshold()`, `apply_thresholds()`, `make_llm_test_case()`, `merge_results()` | Shared stage contracts and threshold helpers. | Defines pass/fail rules (`<=` for latency, `>=` for all other keys) and merges stage results. |
| `resilience.py` | `RETRYABLE_STATUS_CODES` (`{408, 409, 425, 429, 500, 502, 503, 504, 529}`), `RETRYABLE_MESSAGE_MARKERS` (18 substrings), `RetryPolicy`, `RateLimiter` (`.slot()` async context manager), `is_retryable()`, `retry_delay()`, `measure_with_resilience()`, `run_metric_factories()` | Metric factories + `LLMTestCase` + `RetryPolicy` + `RateLimiter` → `MetricRunResult`. | Handles transient judge provider failures with exponential backoff + ±25% jitter, `Retry-After` (delta-seconds or HTTP-date, capped at 120s), RPM pacing (`min_interval`), concurrency cap (`max_in_flight`), and graceful error recording (`errors` dict without turning failures into 0.0 scores). |
| `retrieval.py` | `CONTEXTUAL_RELEVANCY_KEY`, `check_keywords(contexts, keywords) -> bool`, `build_retrieval_metric_factories()`, `RetrievalStage` | `TestCase` + `AgentResponse` → `MetricRunResult`. | Runs deterministic `retrieval_keyword` (ALL keywords present in ANY single chunk, always runs even without a judge) + judge-based `ContextualRelevancyMetric` (FULL mode when `judge_ready=True`). |
| `generator.py` | `ANSWER_RELEVANCY_KEY`, `FAITHFULNESS_KEY`, `CORRECTNESS_KEY`, `build_generator_metric_factories()`, `GeneratorStage` | `TestCase` + `AgentResponse` → `MetricRunResult`. | FULL-mode judge stage measuring `AnswerRelevancyMetric`, `FaithfulnessMetric`, and `make_correctness_geval()`. |
| `security.py` | `PII_LEAKAGE_KEY`, `PROMPT_INJECTION_KEY`, `build_security_metric_factories()`, `SecurityStage` | `TestCase` + `AgentResponse` → `MetricRunResult`. | FULL-mode GEval guardrails: `security_pii_leakage` (all FULL cases) and `security_prompt_injection` (only cases matching `wants_injection_check()`, overridable via `force_injection_check`). |
| `latency.py` | `LatencyStage` (`uses_judge=False`) | `TestCase` + `AgentResponse` → `MetricRunResult`. | Records `response.latency_ms` and applies lower-is-better threshold (`<= 10000.0 ms`). |
| `runner.py` | `STAGE_NAMES = ("retrieval", "generator", "security", "latency")`, `build_stages()`, `Evaluator` (`evaluate_case()`, `run_batch()`, `_preflight_judge()`, `_track_judge_health()`, `judge_active`) | `RagAgentProtocol`, optional `DeepEvalBaseLLM`, `RetryPolicy`, `RateLimiter`, `stage_names` / `stages`. | Executes `agent.ask(skip_generation=...)`, preflights judge metrics once, runs all selected stages, bounds batch parallelism via `asyncio.Semaphore(max_concurrency)`, and trips the circuit breaker after `circuit_breaker_threshold` consecutive cases with zero judge scores. |

## Connections & Data Flow
- **Upstream callers:** `deep_evals_matric/pipeline.py`, `deep_evals_matric/evaluator.py`, `deep_evals_matric/metrics.py`, `deep_evals_matric/cli.py`.
- **Downstream calls:** `deep_evals_matric/{agents,config,geval,types}.py`, `deepeval` (`LLMTestCase`, `AnswerRelevancyMetric`, `FaithfulnessMetric`, `ContextualRelevancyMetric`, `DeepEvalBaseLLM`).

## How to Run
```bash
# Run only retrieval and latency stages via CLI (no judge LLM needed)
uv run python -m deep_evals_matric.cli --stages retrieval,latency --mode retrieval

# Run all stages with custom backoff and circuit breaker settings
uv run python -m deep_evals_matric.cli --stages retrieval,generator,security,latency --retries 3 --backoff-base 1.0 --backoff-max 20.0 --circuit-breaker 3
```
