"""Evaluator: runs test cases against a RAG agent and scores the responses."""

from __future__ import annotations

import asyncio
import logging

from deepeval.models import DeepEvalBaseLLM

from .agents import RagAgentProtocol
from .config import DEFAULT_THRESHOLD, METRIC_THRESHOLDS
from .geval import wants_injection_check
from .metrics import (
    LATENCY_KEY,
    MetricRunResult,
    build_judge_metric_factories,
    calculate_deepeval_metrics,
)
from .types import AgentResponse, EvalResult, ScoringMode, TestCase

logger = logging.getLogger(__name__)


class Evaluator:
    """Evaluates test cases against a RAG agent.

    ``judge`` is the optional ``DeepEvalBaseLLM`` used for LLM-judged
    metrics (built-ins plus GEval). When it is unavailable (or DeepEval's
    default model is not configured), judge metrics are skipped once with a
    single warning instead of failing every case.

    ``max_concurrency`` bounds how many cases run in parallel; keep it low
    enough to respect provider rate limits. ``max_retries`` is the number of
    attempts per metric measurement.
    """

    def __init__(
        self,
        agent: RagAgentProtocol,
        judge: DeepEvalBaseLLM | None = None,
        *,
        max_concurrency: int = 4,
        max_retries: int = 2,
    ) -> None:
        self.agent = agent
        self.judge = judge
        self.max_retries = max_retries
        self._semaphore = asyncio.Semaphore(max(1, max_concurrency))
        self._judge_checked = False
        self._judge_active = True

    async def evaluate_case(self, case: TestCase) -> EvalResult:
        """Run a single test case through the agent and calculate metrics."""
        # Retrieval-only cases skip generation: the answer is not scored,
        # so the agent saves the LLM call (time + tokens).
        response = await self.agent.ask(
            case.question, skip_generation=case.scoring_mode is not ScoringMode.FULL
        )

        scores: dict[str, float] = {}
        pass_fail: dict[str, bool] = {}
        errors: dict[str, str] = {}

        # 1. Retriever evaluation (always runs)
        if case.expected_evidence_keywords:
            keyword_match = self._check_keywords(
                response.context, case.expected_evidence_keywords
            )
            scores["retrieval_keyword"] = 1.0 if keyword_match else 0.0
            pass_fail["retrieval_keyword"] = keyword_match

        # 2. Generator evaluation (only if mode is FULL)
        if case.scoring_mode is ScoringMode.FULL:
            if not self._judge_checked:
                self._preflight_judge()
            if self._judge_active:
                run = await self._run_judge_metrics(case, response)
                for key, score in run.scores.items():
                    scores[key] = score
                    threshold = METRIC_THRESHOLDS.get(key, DEFAULT_THRESHOLD)
                    pass_fail[key] = score >= threshold
                errors.update(run.errors)
                if run.judge_unavailable:
                    self._judge_active = False
                    first_error = next(iter(run.errors.values()), "unknown error")
                    logger.warning(
                        "LLM-judge metrics disabled for the rest of this run: %s", first_error
                    )

        # 3. Latency (milliseconds; lower is better)
        latency_threshold = METRIC_THRESHOLDS.get(LATENCY_KEY, 1000.0)
        scores[LATENCY_KEY] = response.latency_ms
        pass_fail[LATENCY_KEY] = response.latency_ms <= latency_threshold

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
        """Construct the judge metrics once; disable them if impossible.

        Building every metric once up front catches misconfiguration (for
        example a missing API key) before any case is evaluated, and avoids
        repeating the same failure for every case.
        """
        self._judge_checked = True
        try:
            for _, factory in build_judge_metric_factories(self.judge):
                factory()
        except Exception as exc:
            self._judge_active = False
            logger.warning(
                "LLM-judge metrics disabled for this run (judge unavailable): %s", exc
            )

    async def _run_judge_metrics(self, case: TestCase, response: AgentResponse) -> MetricRunResult:
        return await calculate_deepeval_metrics(
            question=case.question,
            actual_output=response.actual_answer,
            retrieval_context=response.context,
            expected_output=case.expected_answer,
            model=self.judge,
            include_prompt_injection=wants_injection_check(case),
            max_retries=self.max_retries,
        )

    def _check_keywords(self, contexts: list[str], keywords: list[str]) -> bool:
        """Check if ALL keywords exist in ANY single chunk."""
        for chunk in contexts:
            chunk_lower = chunk.lower()
            if all(keyword.lower() in chunk_lower for keyword in keywords):
                return True
        return False

    async def run_batch(self, cases: list[TestCase]) -> list[EvalResult]:
        """Evaluate all cases, bounded by the concurrency semaphore."""

        async def bounded(case: TestCase) -> EvalResult:
            async with self._semaphore:
                return await self.evaluate_case(case)

        return list(await asyncio.gather(*(bounded(case) for case in cases)))
