"""Retrieval evaluation: evidence-keyword matching + contextual relevancy.

Two complementary checks live in this file:

- ``retrieval_keyword`` (deterministic, no LLM): ALL expected evidence
  keywords appear in ANY single retrieved chunk. Runs for every case and
  needs no judge — perfect for fast, free retrieval regression tests.
- ``contextual_relevancy`` (judge): DeepEval's built-in judge metric for how
  relevant the retrieved chunks are to the question. Like every judge
  metric it only runs for FULL-mode cases (retrieval-only cases skip all
  judge calls, saving time and tokens).

Test this stage alone with ``Evaluator(stage_names=["retrieval"])`` and
``judge=None``: the keyword score is fully offline, so retrieval quality can
be regression-tested without burning any provider quota.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Final

from deepeval.metrics import ContextualRelevancyMetric
from deepeval.models import DeepEvalBaseLLM

from ..config import METRIC_THRESHOLDS
from ..types import AgentResponse, ScoringMode, TestCase
from .base import (
    RETRIEVAL_KEYWORD_KEY,
    AsyncMeasurable,
    MetricFactory,
    MetricRunResult,
    make_llm_test_case,
    merge_results,
)
from .resilience import RateLimiter, RetryPolicy, run_metric_factories

__all__ = [
    "CONTEXTUAL_RELEVANCY_KEY",
    "RetrievalStage",
    "build_retrieval_metric_factories",
    "check_keywords",
]

logger = logging.getLogger(__name__)

#: Score key of the judge-based contextual relevancy metric.
CONTEXTUAL_RELEVANCY_KEY: Final[str] = "contextual_relevancy"


def check_keywords(contexts: list[str], keywords: list[str]) -> bool:
    """True when ALL keywords appear in ANY single retrieved chunk."""
    for chunk in contexts:
        chunk_lower = chunk.lower()
        if all(keyword.lower() in chunk_lower for keyword in keywords):
            return True
    return False


def build_retrieval_metric_factories(
    judge: DeepEvalBaseLLM | None,
) -> list[tuple[str, MetricFactory]]:
    """``(score_key, factory)`` pairs for the judge-based retrieval metrics."""
    def make_contextual_relevancy() -> AsyncMeasurable:
        return ContextualRelevancyMetric(
            threshold=METRIC_THRESHOLDS[CONTEXTUAL_RELEVANCY_KEY],
            model=judge,
            include_reason=False,
        )

    return [(CONTEXTUAL_RELEVANCY_KEY, make_contextual_relevancy)]


@dataclass
class RetrievalStage:
    """Retrieval scoring: keyword evidence (offline) + contextual relevancy.

    ``metric_factories`` optionally replaces the built-in judge metric
    factory list — inject fakes in tests, or custom retrieval metrics in
    production, without touching the stage logic. ``judge_ready`` gates only
    the contextual-relevancy metric: when the runner clears it (judge
    misconfigured or circuit breaker tripped), the deterministic keyword
    score keeps being produced.
    """

    judge: DeepEvalBaseLLM | None = None
    policy: RetryPolicy = field(default_factory=RetryPolicy)
    rate_limiter: RateLimiter = field(default_factory=RateLimiter)
    include_contextual_relevancy: bool = True
    metric_factories: list[tuple[str, MetricFactory]] | None = None
    name: str = "retrieval"
    uses_judge: bool = True
    judge_ready: bool = True

    async def run(self, case: TestCase, response: AgentResponse) -> MetricRunResult:
        result = MetricRunResult()

        # 1. Deterministic evidence-keyword check (always runs, no judge).
        if case.expected_evidence_keywords:
            matched = check_keywords(response.context, case.expected_evidence_keywords)
            result.scores[RETRIEVAL_KEYWORD_KEY] = 1.0 if matched else 0.0
            result.pass_fail[RETRIEVAL_KEYWORD_KEY] = matched

        # 2. Judge-based contextual relevancy (FULL-mode, judge ready).
        if not self.include_contextual_relevancy or not self.judge_ready:
            return result
        if case.scoring_mode is not ScoringMode.FULL:
            return result

        factories = (
            self.metric_factories
            if self.metric_factories is not None
            else build_retrieval_metric_factories(self.judge)
        )
        if not factories:
            return result
        test_case = make_llm_test_case(
            case.question, response.actual_answer, response.context, case.expected_answer
        )
        judged = await run_metric_factories(factories, test_case, self.policy, self.rate_limiter)
        return merge_results(result, judged)

    def preflight(self) -> None:
        """Construct the judge metric once to fail fast on misconfiguration."""
        factories = (
            self.metric_factories
            if self.metric_factories is not None
            else build_retrieval_metric_factories(self.judge)
        )
        for _, factory in factories:
            factory()
