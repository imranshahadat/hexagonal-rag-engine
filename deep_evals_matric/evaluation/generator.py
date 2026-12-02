"""Generator evaluation: how good is the *answer* the LLM wrote.

Three judge-based metrics score the generated answer (FULL-mode cases only;
retrieval-only cases skip generation entirely and therefore this stage):

- ``answer_relevancy`` — does the answer actually address the question;
- ``faithfulness`` — is the answer grounded in the retrieved context;
- ``correctness`` — GEval: factual correctness against the golden answer,
  including abstention credit for unanswerable questions.

Test this stage alone by constructing :class:`GeneratorStage` with
``metric_factories=`` fake factories (each returning a stub metric whose
``a_measure`` returns a canned score): no provider, no network, fully
deterministic assertions on scores, pass/fail decisions and error records.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Final

from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric
from deepeval.models import DeepEvalBaseLLM

from ..config import METRIC_THRESHOLDS
from ..geval import make_correctness_geval
from ..types import AgentResponse, ScoringMode, TestCase
from .base import (
    AsyncMeasurable,
    MetricFactory,
    MetricRunResult,
    make_llm_test_case,
)
from .resilience import RateLimiter, RetryPolicy, run_metric_factories

__all__ = [
    "ANSWER_RELEVANCY_KEY",
    "CORRECTNESS_KEY",
    "FAITHFULNESS_KEY",
    "GeneratorStage",
    "build_generator_metric_factories",
]

logger = logging.getLogger(__name__)

#: Score key of the answer relevancy metric.
ANSWER_RELEVANCY_KEY: Final[str] = "answer_relevancy"

#: Score key of the faithfulness metric.
FAITHFULNESS_KEY: Final[str] = "faithfulness"

#: Score key of the GEval correctness metric.
CORRECTNESS_KEY: Final[str] = "correctness"


def build_generator_metric_factories(
    judge: DeepEvalBaseLLM | None,
) -> list[tuple[str, MetricFactory]]:
    """``(score_key, factory)`` pairs for the judge-based generator metrics."""
    def make_answer_relevancy() -> AsyncMeasurable:
        return AnswerRelevancyMetric(
            threshold=METRIC_THRESHOLDS[ANSWER_RELEVANCY_KEY],
            model=judge,
            include_reason=False,
        )

    def make_faithfulness() -> AsyncMeasurable:
        return FaithfulnessMetric(
            threshold=METRIC_THRESHOLDS[FAITHFULNESS_KEY],
            model=judge,
            include_reason=False,
        )

    return [
        (ANSWER_RELEVANCY_KEY, make_answer_relevancy),
        (FAITHFULNESS_KEY, make_faithfulness),
        (CORRECTNESS_KEY, lambda: make_correctness_geval(judge)),
    ]


@dataclass
class GeneratorStage:
    """Judge-based scoring of the generated answer.

    ``judge_ready`` is cleared by the runner when the judge cannot be
    constructed or keeps failing; the stage then returns an empty result
    instead of retrying into a dead provider for every case.
    """

    judge: DeepEvalBaseLLM | None = None
    policy: RetryPolicy = field(default_factory=RetryPolicy)
    rate_limiter: RateLimiter = field(default_factory=RateLimiter)
    metric_factories: list[tuple[str, MetricFactory]] | None = None
    name: str = "generator"
    uses_judge: bool = True
    judge_ready: bool = True

    async def run(self, case: TestCase, response: AgentResponse) -> MetricRunResult:
        if case.scoring_mode is not ScoringMode.FULL:
            return MetricRunResult()  # retrieval-only cases are not answer-scored
        if not self.judge_ready:
            return MetricRunResult()

        factories = (
            self.metric_factories
            if self.metric_factories is not None
            else build_generator_metric_factories(self.judge)
        )
        if not factories:
            return MetricRunResult()
        test_case = make_llm_test_case(
            case.question, response.actual_answer, response.context, case.expected_answer
        )
        return await run_metric_factories(factories, test_case, self.policy, self.rate_limiter)

    def preflight(self) -> None:
        """Construct the judge metrics once to fail fast on misconfiguration."""
        factories = (
            self.metric_factories
            if self.metric_factories is not None
            else build_generator_metric_factories(self.judge)
        )
        for _, factory in factories:
            factory()
