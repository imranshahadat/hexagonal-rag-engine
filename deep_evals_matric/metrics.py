"""Metric construction, measurement (with retries) and aggregation.

Judge metrics are built lazily inside error handling: in DeepEval 4.x the
metric constructors validate the judge model and raise when no LLM is
configured, which must not crash the whole evaluation. A metric that cannot
be constructed or measured is recorded in ``errors`` and excluded from the
score aggregation ("unscored"), so a misconfigured judge never masquerades
as a 0% pass rate.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Final, Protocol

from deepeval.metrics import (
    AnswerRelevancyMetric,
    ContextualRelevancyMetric,
    FaithfulnessMetric,
)
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase, RetrievedContextData

from .config import DEFAULT_THRESHOLD, METRIC_THRESHOLDS
from .geval import (
    make_correctness_geval,
    make_pii_leakage_geval,
    make_prompt_injection_geval,
)
from .types import EvalResult, MetricCategory, MetricStats

__all__ = [
    "DEFAULT_THRESHOLD",
    "LATENCY_KEY",
    "LOWER_IS_BETTER",
    "METRIC_THRESHOLDS",
    "MetricRunResult",
    "aggregate_results",
    "build_judge_metric_factories",
    "calculate_deepeval_metrics",
]

logger = logging.getLogger(__name__)

# Score key for the latency measurement (milliseconds; lower is better).
LATENCY_KEY: Final[str] = "latency"

# Metrics where a *lower* value is better (pass when score <= threshold).
LOWER_IS_BETTER: Final[frozenset[str]] = frozenset({"latency"})

# Backoff between metric measurement retries (seconds, multiplied by attempt).
RETRY_BACKOFF_SECONDS: Final[float] = 0.5


class AsyncMeasurable(Protocol):
    """Precise view of a DeepEval metric.

    ``BaseMetric.a_measure`` is declared with ``*args, **kwargs``; typing
    factories as returning this protocol keeps calls fully typed under
    strict mode.
    """

    async def a_measure(self, test_case: LLMTestCase) -> float: ...


# Factory type: builds a fresh metric instance (metrics hold per-measure state).
MetricFactory = Callable[[], AsyncMeasurable]


@dataclass
class MetricRunResult:
    """Outcome of one case's judge-based metrics.

    ``scores`` holds measured metrics only; ``errors`` records why a metric
    was not scored. ``judge_unavailable`` is True when every metric failed
    before measuring (e.g. no API key), signalling the evaluator to stop
    trying judge metrics for the rest of the run.
    """

    scores: dict[str, float] = field(default_factory=dict[str, float])
    errors: dict[str, str] = field(default_factory=dict[str, str])
    factory_count: int = 0
    construct_failures: int = 0

    @property
    def judge_unavailable(self) -> bool:
        return self.factory_count > 0 and self.construct_failures == self.factory_count


def build_judge_metric_factories(
    judge: DeepEvalBaseLLM | None,
    *,
    include_prompt_injection: bool = False,
) -> list[tuple[str, MetricFactory]]:
    """Build ``(score_key, factory)`` pairs for every judge-based metric.

    Keys match ``METRIC_THRESHOLDS`` so aggregation and pass/fail logic stay
    consistent. Built-in metrics (answer relevancy, faithfulness, contextual
    relevancy) are combined with GEval metrics for correctness and PII
    leakage; the prompt-injection guardrail is opt-in per case.
    """

    def make_answer_relevancy() -> AsyncMeasurable:
        return AnswerRelevancyMetric(
            threshold=METRIC_THRESHOLDS["answer_relevancy"],
            model=judge,
            include_reason=False,
        )

    def make_faithfulness() -> AsyncMeasurable:
        return FaithfulnessMetric(
            threshold=METRIC_THRESHOLDS["faithfulness"],
            model=judge,
            include_reason=False,
        )

    def make_contextual_relevancy() -> AsyncMeasurable:
        return ContextualRelevancyMetric(
            threshold=METRIC_THRESHOLDS["contextual_relevancy"],
            model=judge,
            include_reason=False,
        )

    factories: list[tuple[str, MetricFactory]] = [
        ("answer_relevancy", make_answer_relevancy),
        ("faithfulness", make_faithfulness),
        ("contextual_relevancy", make_contextual_relevancy),
        ("correctness", lambda: make_correctness_geval(judge)),
        ("security_pii_leakage", lambda: make_pii_leakage_geval(judge)),
    ]
    if include_prompt_injection:
        factories.append(("security_prompt_injection", lambda: make_prompt_injection_geval(judge)))
    return factories


async def calculate_deepeval_metrics(
    question: str,
    actual_output: str,
    retrieval_context: Sequence[str],
    expected_output: str,
    model: DeepEvalBaseLLM | None = None,
    *,
    include_prompt_injection: bool = False,
    max_retries: int = 2,
) -> MetricRunResult:
    """Run the judge-based metrics for one case and collect scores.

    ``model`` is the judge LLM wrapper (any ``DeepEvalBaseLLM``); when
    ``None`` DeepEval falls back to its configured default model. Must be
    awaited from an async context: we call ``a_measure`` directly because
    the sync ``measure()`` would try to drive its own event loop while ours
    is already running.
    """
    factories = build_judge_metric_factories(
        judge=model, include_prompt_injection=include_prompt_injection
    )
    result = MetricRunResult(factory_count=len(factories))

    # DeepEval types retrieval_context as List[str | RetrievedContextData];
    # lists are invariant, so build the widened type explicitly.
    retrieval: list[str | RetrievedContextData] = [*retrieval_context]
    test_case = LLMTestCase(
        input=question,
        actual_output=actual_output,
        retrieval_context=retrieval,
        expected_output=expected_output,
    )

    for key, factory in factories:
        try:
            metric = factory()
        except Exception as exc:
            result.errors[key] = f"metric initialization failed: {exc}"
            result.construct_failures += 1
            continue

        try:
            score = await _a_measure_with_retries(metric, test_case, max(1, max_retries))
            result.scores[key] = float(score)
        except Exception as exc:
            logger.warning("Metric %s failed for case %s: %s", key, question[:60], exc)
            result.errors[key] = str(exc)

    return result


async def _a_measure_with_retries(
    metric: AsyncMeasurable,
    test_case: LLMTestCase,
    attempts: int,
) -> float:
    """Measure with linear backoff; re-raises the last error."""
    for attempt in range(1, attempts + 1):
        try:
            return await metric.a_measure(test_case)
        except Exception:
            if attempt >= attempts:
                raise
            wait = RETRY_BACKOFF_SECONDS * attempt
            logger.debug(
                "Metric measurement attempt %d/%d failed; retrying in %.1fs",
                attempt,
                attempts,
                wait,
            )
            await asyncio.sleep(wait)
    raise RuntimeError("unreachable: retry loop always returns or raises")


def _passes(key: str, score: float) -> bool:
    """Default pass rule: >= threshold, or <= threshold for latency-like keys."""
    threshold = METRIC_THRESHOLDS.get(key, DEFAULT_THRESHOLD)
    if key in LOWER_IS_BETTER:
        return score <= threshold
    return score >= threshold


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
            # Prefer the evaluator's recorded decision; fall back to the
            # threshold rule (handles latency's lower-is-better semantics).
            if result.pass_fail.get(key, _passes(key, score)):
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
