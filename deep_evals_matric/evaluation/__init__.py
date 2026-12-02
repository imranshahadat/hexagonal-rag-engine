"""Stage-based evaluation pipeline: one module per concern.

Each stage scores one slice of a RAG answer and is independently testable:

- :mod:`.retrieval` — evidence-keyword match (offline) + contextual relevancy;
- :mod:`.generator` — answer relevancy + faithfulness + correctness;
- :mod:`.security`  — PII-leakage + prompt-injection guardrails;
- :mod:`.latency`   — milliseconds per case (lower is better).

Shared contracts live in :mod:`.base` (``EvalStage``, ``MetricRunResult``,
threshold rules), provider-failure handling in :mod:`.resilience`
(retries with exponential backoff, ``Retry-After``, rate limiting, circuit
breaker), and :mod:`.runner` composes the stages into ``Evaluator``.
"""

from __future__ import annotations

from .base import (
    LATENCY_KEY,
    LOWER_IS_BETTER,
    RETRIEVAL_KEYWORD_KEY,
    AsyncMeasurable,
    EvalStage,
    MetricFactory,
    MetricRunResult,
    apply_thresholds,
    make_llm_test_case,
    merge_results,
    passes_threshold,
)
from .generator import GeneratorStage, build_generator_metric_factories
from .latency import LatencyStage
from .resilience import (
    RateLimiter,
    RetryPolicy,
    is_retryable,
    measure_with_resilience,
    retry_delay,
    run_metric_factories,
)
from .retrieval import RetrievalStage, build_retrieval_metric_factories, check_keywords
from .runner import STAGE_NAMES, Evaluator, build_stages
from .security import SecurityStage, build_security_metric_factories

__all__ = [
    "LATENCY_KEY",
    "LOWER_IS_BETTER",
    "RETRIEVAL_KEYWORD_KEY",
    "STAGE_NAMES",
    "AsyncMeasurable",
    "EvalStage",
    "Evaluator",
    "GeneratorStage",
    "LatencyStage",
    "MetricFactory",
    "MetricRunResult",
    "RateLimiter",
    "RetrievalStage",
    "RetryPolicy",
    "SecurityStage",
    "apply_thresholds",
    "build_generator_metric_factories",
    "build_retrieval_metric_factories",
    "build_security_metric_factories",
    "build_stages",
    "check_keywords",
    "is_retryable",
    "make_llm_test_case",
    "measure_with_resilience",
    "merge_results",
    "passes_threshold",
    "retry_delay",
    "run_metric_factories",
]
