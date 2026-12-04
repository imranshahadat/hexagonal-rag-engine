"""Per-case evaluation runner composing the independently testable stages.

:class:`Evaluator` keeps its v2.0 constructor contract
(``agent, judge, max_concurrency, max_retries``) and delegates the actual
scoring to the stage pipeline:

- ``retrieval`` — evidence keywords (offline) + contextual relevancy (judge);
- ``generator`` — answer relevancy + faithfulness + correctness (judge);
- ``security``  — PII leakage + prompt injection guardrails (judge);
- ``latency``   — milliseconds, lower is better (offline).

Select a subset (in any order) with ``stage_names=("retrieval", "latency")``
to test one slice in isolation — retrieval/latency need no judge at all.

Judge health handling (the 429/503 story):

1. *Preflight*: each judge stage constructs its metrics once before the
   first FULL case; a stage that cannot construct is disabled immediately
   with one warning instead of failing every case.
2. *Resilience*: every judge measurement goes through
   ``resilience.measure_with_retries`` — exponential backoff + jitter for
   429/5xx/timeout failures, honouring ``Retry-After``, paced by the shared
   :class:`~deep_evals_matric.evaluation.resilience.RateLimiter`.
3. *Circuit breaker*: when ``policy.circuit_breaker_threshold`` consecutive
   cases produce zero judge scores, judge stages are disabled for the rest
   of the run with a loud warning — one dead provider no longer drags every
   remaining case through a full retry cycle before recording "unscored".
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from typing import Any, Final

from deepeval.models import DeepEvalBaseLLM

from ..agents import RagAgentProtocol
from ..config import EvalConfigError
from ..types import EvalResult, ScoringMode, TestCase
from .base import EvalStage
from .generator import GeneratorStage
from .latency import LatencyStage
from .resilience import RateLimiter, RetryPolicy
from .retrieval import RetrievalStage, check_keywords
from .security import SecurityStage

__all__ = ["STAGE_NAMES", "Evaluator", "build_stages"]

logger = logging.getLogger(__name__)

#: Every stage the runner can compose, in default order.
STAGE_NAMES: Final[tuple[str, ...]] = ("retrieval", "generator", "security", "latency")


def build_stages(
    judge: DeepEvalBaseLLM | None,
    *,
    policy: RetryPolicy,
    rate_limiter: RateLimiter,
    stage_names: Sequence[str] | None = None,
) -> tuple[EvalStage, ...]:
    """Instantiate the requested stages in the given order.

    ``stage_names`` is ``None`` (all stages, default order) or any
    subset/order of :data:`STAGE_NAMES` — e.g. ``("retrieval", "latency")``
    for a fully offline retrieval run. Unknown names raise
    :class:`EvalConfigError` so typos fail fast before any case runs.
    """
    builders: dict[str, Callable[[], EvalStage]] = {
        "retrieval": lambda: RetrievalStage(judge=judge, policy=policy, rate_limiter=rate_limiter),
        "generator": lambda: GeneratorStage(judge=judge, policy=policy, rate_limiter=rate_limiter),
        "security": lambda: SecurityStage(judge=judge, policy=policy, rate_limiter=rate_limiter),
        "latency": lambda: LatencyStage(),
    }
    names = tuple(stage_names) if stage_names is not None else STAGE_NAMES
    if not names:
        raise EvalConfigError("No evaluation stages selected; pass stage_names or leave it unset.")
    unknown = [name for name in names if name not in builders]
    if unknown:
        valid = ", ".join(STAGE_NAMES)
        raise EvalConfigError(f"Unknown evaluation stage(s) {unknown}. Valid stages: {valid}.")
    return tuple(builders[name]() for name in names)


class Evaluator:
    """Evaluates test cases against a RAG agent through the stage pipeline.

    ``judge`` is the optional ``DeepEvalBaseLLM`` used by the judge stages.
    ``max_concurrency`` bounds how many cases run in parallel (keep it low
    enough to respect provider rate limits); ``max_retries`` is the number
    of attempts per judge metric measurement (``policy`` overrides it).
    """

    def __init__(
        self,
        agent: RagAgentProtocol,
        judge: DeepEvalBaseLLM | None = None,
        *,
        max_concurrency: int = 4,
        max_retries: int = 2,
        policy: RetryPolicy | None = None,
        rate_limiter: RateLimiter | None = None,
        stage_names: Sequence[str] | None = None,
        stages: Sequence[EvalStage] | None = None,
    ) -> None:
        self.agent = agent
        self.judge = judge
        self.max_retries = max_retries
        self.policy = policy if policy is not None else RetryPolicy(max_retries=max_retries)
        self.rate_limiter = rate_limiter if rate_limiter is not None else RateLimiter()
        self._semaphore = asyncio.Semaphore(max(1, max_concurrency))
        self.stages: tuple[EvalStage, ...] = (
            tuple(stages)
            if stages is not None
            else build_stages(
                judge,
                policy=self.policy,
                rate_limiter=self.rate_limiter,
                stage_names=stage_names,
            )
        )
        self._judge_stages = tuple(stage for stage in self.stages if stage.uses_judge)
        self._judge_checked = False
        self._judge_active = True
        self._consecutive_judge_failures = 0
        self._last_judge_error: str | None = None

    @property
    def judge_active(self) -> bool:
        """False once the judge was disabled (misconfiguration or breaker)."""
        return self._judge_active

    async def evaluate_case(self, case: TestCase) -> EvalResult:
        """Run a single test case through the agent and the stage pipeline."""
        # Optional LangSmith tracing: attach automated evaluator scores back to
        # the traced RAG run when `project6_1.core.observability` is available.
        span_cm: Any = nullcontext(None)
        record_batch_fn: Any = None
        try:
            from project6_1.core.observability import record_batch_eval_feedback, trace_span

            span_cm = trace_span(
                f"eval.case.{case.id}",
                run_type="chain",
                inputs={"case_id": case.id, "question": case.question},
                tags=["pipeline:eval", f"tier:{case.tier}", f"type:{case.test_type}"],
                metadata={
                    "case_id": case.id,
                    "tier": case.tier,
                    "test_type": case.test_type,
                    "scoring_mode": case.scoring_mode.value,
                },
            )
            record_batch_fn = record_batch_eval_feedback
        except Exception:
            span_cm = nullcontext(None)

        async with span_cm as eval_span:
            # Retrieval-only cases skip generation: the answer is not scored,
            # so the agent saves the LLM call (time + tokens).
            response = await self.agent.ask(
                case.question, skip_generation=case.scoring_mode is not ScoringMode.FULL
            )
            if case.scoring_mode is ScoringMode.FULL and not self._judge_checked:
                self._preflight_judge()

            scores: dict[str, float] = {}
            pass_fail: dict[str, bool] = {}
            errors: dict[str, str] = {}
            judge_attempted = False
            judge_scored = False

            for stage in self.stages:
                # Each stage self-gates its judge part on ``judge_ready``; a stage
                # like retrieval keeps scoring its deterministic part here.
                outcome = await stage.run(case, response)
                scores.update(outcome.scores)
                pass_fail.update(outcome.pass_fail)
                errors.update(outcome.errors)
                if stage.uses_judge and outcome.factory_count > 0:
                    judge_attempted = True
                    if outcome.scores:
                        judge_scored = True
                    if outcome.errors:
                        self._last_judge_error = next(iter(outcome.errors.values()))

            self._track_judge_health(judge_attempted, judge_scored)

            if eval_span is not None:
                eval_span.set_outputs({"scores": scores, "pass_fail": pass_fail, "errors": errors})
            target_run_id = getattr(response, "run_id", None) or (
                getattr(eval_span, "run_id", None) if eval_span is not None else None
            )
            if target_run_id and scores and record_batch_fn is not None:
                record_batch_fn(
                    str(target_run_id),
                    scores,
                    pass_fail,
                    comment=f"case={case.id} tier={case.tier}",
                )

            return EvalResult(
                case_id=case.id,
                question=case.question,
                tier=case.tier,
                test_type=case.test_type,
                expected_answer=case.expected_answer,
                agent_response=response,
                scores=scores,
                pass_fail=pass_fail,
                errors=errors,
            )

    def _preflight_judge(self) -> None:
        """Construct every judge stage's metrics once; disable broken parts.

        Building each stage's metrics up front catches misconfiguration (for
        example a missing API key) before any case is evaluated, and avoids
        repeating the same failure for every case. Only the judge part of a
        stage is disabled — deterministic scoring (retrieval keywords,
        latency) always continues.
        """
        self._judge_checked = True
        for stage in self._judge_stages:
            try:
                stage.preflight()
            except Exception as exc:
                stage.judge_ready = False
                logger.warning("Stage %r judge metrics disabled: %s", stage.name, exc)
        self._judge_active = any(stage.judge_ready for stage in self._judge_stages)

    def _track_judge_health(self, attempted: bool, scored: bool) -> None:
        """Circuit breaker: stop hammering a judge provider that keeps failing.

        A case "counts" when its judge stages attempted measurements; if no
        metric scored, the failure counter rises. Once it reaches
        ``policy.circuit_breaker_threshold`` (0 = never trip), the judge part
        of every judge stage is disabled for the rest of the run; keyword
        and latency scoring continue unaffected.
        """
        if not self._judge_active or not attempted:
            return
        if scored:
            self._consecutive_judge_failures = 0
            return
        self._consecutive_judge_failures += 1
        threshold = self.policy.circuit_breaker_threshold
        if threshold > 0 and self._consecutive_judge_failures >= threshold:
            self._judge_active = False
            for stage in self._judge_stages:
                stage.judge_ready = False
            logger.warning(
                "Judge metrics disabled for the rest of this run: %d consecutive "
                "case(s) produced no judge scores (last error: %s). Raise "
                "--circuit-breaker, or set it to 0 to keep retrying.",
                self._consecutive_judge_failures,
                self._last_judge_error or "unknown",
            )

    def _check_keywords(self, contexts: list[str], keywords: list[str]) -> bool:
        """Backwards-compatible delegate to :func:`retrieval.check_keywords`."""
        return check_keywords(contexts, keywords)

    async def run_batch(self, cases: list[TestCase]) -> list[EvalResult]:
        """Evaluate all cases, bounded by the concurrency semaphore."""

        async def bounded(case: TestCase) -> EvalResult:
            async with self._semaphore:
                return await self.evaluate_case(case)

        return list(await asyncio.gather(*(bounded(case) for case in cases)))
