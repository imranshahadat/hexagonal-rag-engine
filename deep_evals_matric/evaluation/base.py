"""Shared stage contracts: metric keys, result records and typing helpers.

The per-case evaluation is split into small, independently testable stages
(retrieval, generator, security, latency). This module holds the pieces
every stage shares:

- :class:`MetricRunResult` — the outcome of one stage for one case;
- the :class:`EvalStage` protocol every stage implements;
- :class:`AsyncMeasurable` / :class:`MetricFactory` — the strict-mode typing
  view of a DeepEval metric and of the factory that builds a fresh instance;
- threshold helpers (``passes_threshold`` / ``apply_thresholds``) so the
  pass/fail rule lives in exactly one place;
- :func:`make_llm_test_case` / :func:`merge_results` utilities.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Final, Protocol

from deepeval.test_case import LLMTestCase, RetrievedContextData

from ..config import DEFAULT_THRESHOLD, METRIC_THRESHOLDS
from ..types import AgentResponse, TestCase

__all__ = [
    "AsyncMeasurable",
    "EvalStage",
    "LATENCY_KEY",
    "LOWER_IS_BETTER",
    "MetricFactory",
    "MetricRunResult",
    "RETRIEVAL_KEYWORD_KEY",
    "apply_thresholds",
    "make_llm_test_case",
    "merge_results",
    "passes_threshold",
]

#: Score key of the latency measurement (milliseconds; lower is better).
LATENCY_KEY: Final[str] = "latency"

#: Score key of the deterministic evidence-keyword retrieval check.
RETRIEVAL_KEYWORD_KEY: Final[str] = "retrieval_keyword"

#: Metrics where a *lower* value is better (pass when score <= threshold).
LOWER_IS_BETTER: Final[frozenset[str]] = frozenset({LATENCY_KEY})


class AsyncMeasurable(Protocol):
    """Precise view of a DeepEval metric.

    ``BaseMetric.a_measure`` is declared with ``*args, **kwargs``; typing
    metrics as returning this protocol keeps calls fully typed under
    strict mode.
    """

    async def a_measure(self, test_case: LLMTestCase) -> float: ...


#: Factory type: builds a fresh metric instance (metrics hold per-measure state).
MetricFactory = Callable[[], AsyncMeasurable]


@dataclass
class MetricRunResult:
    """Outcome of one evaluation stage for one case.

    ``scores`` holds measured metrics only; ``errors`` records why a metric
    was not scored; ``pass_fail`` carries the threshold decision for every
    score. ``judge_unavailable`` is True when every judge metric failed
    *before* measuring (e.g. no API key), signalling the runner to stop
    trying judge metrics for the rest of the run.
    """

    scores: dict[str, float] = field(default_factory=dict[str, float])
    pass_fail: dict[str, bool] = field(default_factory=dict[str, bool])
    errors: dict[str, str] = field(default_factory=dict[str, str])
    factory_count: int = 0
    construct_failures: int = 0

    @property
    def judge_unavailable(self) -> bool:
        return self.factory_count > 0 and self.construct_failures == self.factory_count

    @property
    def measured(self) -> int:
        return len(self.scores)


def passes_threshold(key: str, score: float) -> bool:
    """Default pass rule: ``>= threshold``, or ``<=`` for lower-is-better keys."""
    threshold = METRIC_THRESHOLDS.get(key, DEFAULT_THRESHOLD)
    if key in LOWER_IS_BETTER:
        return score <= threshold
    return score >= threshold


def apply_thresholds(scores: Mapping[str, float]) -> dict[str, bool]:
    """Pass/fail decision for every score, per the shared threshold rules."""
    return {key: passes_threshold(key, score) for key, score in scores.items()}


def make_llm_test_case(
    question: str,
    actual_output: str,
    retrieval_context: Sequence[str],
    expected_output: str,
) -> LLMTestCase:
    """Build the DeepEval test case shared by every judge metric.

    DeepEval types ``retrieval_context`` as ``list[str | RetrievedContextData]``;
    lists are invariant, so build the widened type explicitly.
    """
    context: list[str | RetrievedContextData] = [*retrieval_context]
    return LLMTestCase(
        input=question,
        actual_output=actual_output,
        retrieval_context=context,
        expected_output=expected_output,
    )


def merge_results(target: MetricRunResult, *parts: MetricRunResult) -> MetricRunResult:
    """Merge stage results into ``target`` (scores, decisions, errors, counts)."""
    for part in parts:
        target.scores.update(part.scores)
        target.pass_fail.update(part.pass_fail)
        target.errors.update(part.errors)
        target.factory_count += part.factory_count
        target.construct_failures += part.construct_failures
    return target


class EvalStage(Protocol):
    """One independently testable slice of the per-case evaluation.

    A stage receives the test case and the agent response and returns its
    own :class:`MetricRunResult`; it holds no cross-case state, so the same
    stage object can be reused across a batch. The runner composes stages;
    pass ``stage_names=(...)`` to ``Evaluator`` to exercise one slice in
    isolation (for example retrieval scoring without any judge LLM).

    ``judge_ready`` gates only the judge-based part of a stage: the runner
    clears it when the judge cannot be constructed or keeps failing, and a
    stage like ``RetrievalStage`` keeps scoring its deterministic part
    (evidence keywords) while its judge metric is skipped.
    """

    name: str
    uses_judge: bool
    judge_ready: bool

    async def run(self, case: TestCase, response: AgentResponse) -> MetricRunResult: ...

    def preflight(self) -> None: ...
