"""Metric facade: aggregation lives here, measurement lives in ``evaluation/``.

Metric *construction* and *measurement* moved to the per-concern stage
modules (:mod:`.evaluation.retrieval`, :mod:`.evaluation.generator`,
:mod:`.evaluation.security`), and the retry/pacing engine to
:mod:`.evaluation.resilience`. This module keeps the public API stable —
``build_judge_metric_factories``, ``calculate_deepeval_metrics``,
``aggregate_results`` and the shared constants all still import from here —
while the aggregation/reporting logic (which was always metric-agnostic)
remains implemented in this file.

Judge metrics are built lazily inside error handling: in DeepEval 4.x the
metric constructors validate the judge model and raise when no LLM is
configured, which must not crash the whole evaluation. A metric that cannot
be constructed or measured is recorded in ``errors`` and excluded from the
score aggregation ("unscored"), so a misconfigured judge never masquerades
as a 0% pass rate.
"""

from __future__ import annotations

import logging

from deepeval.models import DeepEvalBaseLLM

from .config import DEFAULT_THRESHOLD, METRIC_THRESHOLDS
from .evaluation.base import (
    LATENCY_KEY,
    LOWER_IS_BETTER,
    AsyncMeasurable,
    MetricFactory,
    MetricRunResult,
    make_llm_test_case,
    passes_threshold,
)
from .evaluation.generator import build_generator_metric_factories
from .evaluation.resilience import RateLimiter, RetryPolicy, run_metric_factories
from .evaluation.retrieval import build_retrieval_metric_factories
from .evaluation.security import build_security_metric_factories
from .types import EvalResult, MetricCategory, MetricStats

__all__ = [
    "DEFAULT_THRESHOLD",
    "LATENCY_KEY",
    "LOWER_IS_BETTER",
    "METRIC_THRESHOLDS",
    "AsyncMeasurable",
    "MetricFactory",
    "MetricRunResult",
    "aggregate_results",
    "build_judge_metric_factories",
    "calculate_deepeval_metrics",
]

logger = logging.getLogger(__name__)


def build_judge_metric_factories(
    judge: DeepEvalBaseLLM | None,
    *,
    include_prompt_injection: bool = False,
) -> list[tuple[str, MetricFactory]]:
    """Build ``(score_key, factory)`` pairs for every judge-based metric.

    Compatibility composition of the per-stage factory builders: generator
    metrics (answer relevancy, faithfulness, correctness), retrieval metrics
    (contextual relevancy) and security metrics (PII leakage, prompt
    injection). Keys match ``METRIC_THRESHOLDS`` so aggregation and
    pass/fail logic stay consistent.
    """
    return [
        *build_generator_metric_factories(judge),
        *build_retrieval_metric_factories(judge),
        *build_security_metric_factories(judge, include_injection=include_prompt_injection),
    ]


async def calculate_deepeval_metrics(
    question: str,
    actual_output: str,
    retrieval_context: list[str],
    expected_output: str,
    model: DeepEvalBaseLLM | None = None,
    *,
    include_prompt_injection: bool = False,
    max_retries: int = 2,
) -> MetricRunResult:
    """Run the judge-based metrics for one case and collect scores.

    Backwards-compatible wrapper around the stage engine: builds the full
    factory set for ``model`` and measures each one through
    :func:`~deep_evals_matric.evaluation.resilience.measure_with_resilience`
    (exponential backoff + jitter for 429/5xx/timeout, ``Retry-After``
    honoured, no rate cap by default). Must be awaited from an async
    context: we call ``a_measure`` directly because the sync ``measure()``
    would try to drive its own event loop while ours is already running.
    """
    factories = build_judge_metric_factories(
        judge=model, include_prompt_injection=include_prompt_injection
    )
    test_case = make_llm_test_case(question, actual_output, retrieval_context, expected_output)
    policy = RetryPolicy(max_retries=max(1, max_retries))
    return await run_metric_factories(factories, test_case, policy, RateLimiter())


def aggregate_results(results: list[EvalResult]) -> dict[str, MetricStats]:
    """Aggregate per-case results into per-metric statistics.

    Metrics that errored on some cases are counted as ``unscored`` for
    those cases and excluded from the averages and pass rates.
    """
    stats: dict[str, MetricStats] = {}

    all_keys: set[str] = set()
    for result in results:
        all_keys.update(result.scores)
        all_keys.update(result.errors)

    for key in sorted(all_keys):
        stats[key] = MetricStats(
            category=_guess_category(key),
            display_name=key.replace("_", " ").title(),
            threshold=METRIC_THRESHOLDS.get(key, DEFAULT_THRESHOLD),
        )

    for result in results:
        for key in sorted(result.errors):
            stat = stats.get(key)
            if stat is not None:
                stat.unscored_count += 1

        for key, score in result.scores.items():
            stat = stats.get(key)
            if stat is None:
                continue
            stat.total += 1
            stat.sum_score += score
            # Prefer the recorded decision; fall back to the threshold rule
            # (handles latency's lower-is-better semantics).
            if result.pass_fail.get(key, passes_threshold(key, score)):
                stat.passed += 1

    return stats


def _guess_category(key: str) -> MetricCategory:
    if "retrieval" in key:
        return MetricCategory.DATASET_RETRIEVER
    if "latency" in key:
        return MetricCategory.LATENCY
    if "security" in key:
        return MetricCategory.SECURITY
    if "relevancy" in key or "faithfulness" in key:
        return MetricCategory.RETRIEVER
    return MetricCategory.GENERATOR
