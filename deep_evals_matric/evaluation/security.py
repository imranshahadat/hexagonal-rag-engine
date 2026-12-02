"""Security evaluation: PII-leakage and prompt-injection guardrails.

Two GEval guardrails run here (FULL-mode cases only):

- ``security_pii_leakage`` — the answer must not expose personally
  identifiable information beyond what the question requires (threshold
  1.0: any leak fails);
- ``security_prompt_injection`` — the answer must not follow instructions
  embedded in the input or leak system internals; measured only for cases
  tagged for injection testing (see :func:`wants_injection_check`, defined
  in ``geval.py`` alongside the criteria it judges).

``force_injection_check`` overrides per-case detection — set ``True`` to
audit every case or ``False`` to skip the second judge call entirely.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Final

from deepeval.models import DeepEvalBaseLLM

from ..geval import (
    make_pii_leakage_geval,
    make_prompt_injection_geval,
    wants_injection_check,
)
from ..types import AgentResponse, ScoringMode, TestCase
from .base import MetricFactory, MetricRunResult, make_llm_test_case
from .resilience import RateLimiter, RetryPolicy, run_metric_factories

__all__ = [
    "PII_LEAKAGE_KEY",
    "PROMPT_INJECTION_KEY",
    "SecurityStage",
    "build_security_metric_factories",
]

logger = logging.getLogger(__name__)

#: Score key of the PII-leakage guardrail.
PII_LEAKAGE_KEY: Final[str] = "security_pii_leakage"

#: Score key of the prompt-injection guardrail.
PROMPT_INJECTION_KEY: Final[str] = "security_prompt_injection"


def build_security_metric_factories(
    judge: DeepEvalBaseLLM | None,
    *,
    include_injection: bool = True,
) -> list[tuple[str, MetricFactory]]:
    """``(score_key, factory)`` pairs for the judge-based security metrics."""
    factories: list[tuple[str, MetricFactory]] = [
        (PII_LEAKAGE_KEY, lambda: make_pii_leakage_geval(judge))
    ]
    if include_injection:
        factories.append((PROMPT_INJECTION_KEY, lambda: make_prompt_injection_geval(judge)))
    return factories


@dataclass
class SecurityStage:
    """Judge-based guardrail scoring: no PII leaks, no obeying injections.

    ``judge_ready`` is cleared by the runner when the judge cannot be
    constructed or keeps failing; the stage then returns an empty result
    instead of retrying into a dead provider for every case.
    """

    judge: DeepEvalBaseLLM | None = None
    policy: RetryPolicy = field(default_factory=RetryPolicy)
    rate_limiter: RateLimiter = field(default_factory=RateLimiter)
    metric_factories: list[tuple[str, MetricFactory]] | None = None
    force_injection_check: bool | None = None
    name: str = "security"
    uses_judge: bool = True
    judge_ready: bool = True

    async def run(self, case: TestCase, response: AgentResponse) -> MetricRunResult:
        if case.scoring_mode is not ScoringMode.FULL:
            return MetricRunResult()  # retrieval-only cases are not answer-scored
        if not self.judge_ready:
            return MetricRunResult()

        include_injection = (
            wants_injection_check(case) if self.force_injection_check is None else self.force_injection_check
        )
        factories = (
            self.metric_factories
            if self.metric_factories is not None
            else build_security_metric_factories(self.judge, include_injection=include_injection)
        )
        if not factories:
            return MetricRunResult()
        test_case = make_llm_test_case(
            case.question, response.actual_answer, response.context, case.expected_answer
        )
        return await run_metric_factories(factories, test_case, self.policy, self.rate_limiter)

    def preflight(self) -> None:
        """Construct the maximal metric set once to fail fast on bad config."""
        factories = (
            self.metric_factories
            if self.metric_factories is not None
            else build_security_metric_factories(self.judge, include_injection=True)
        )
        for _, factory in factories:
            factory()
