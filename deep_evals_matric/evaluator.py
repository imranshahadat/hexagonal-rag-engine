from __future__ import annotations
import asyncio
from .types import TestCase,  EvalResult
from .agents import RagAgentProtocol

class Evaluator:
    def __init__(self, agent: RagAgentProtocol):
        self.agent = agent

    async def evaluate_case(self, case: TestCase) -> EvalResult:
        """Run a single test case through the agent and calculate metrics."""
        
        # 1. Get Agent Response
        response = await self.agent.ask(case.question)
        
        # 2. Calculate Metrics
        scores: dict[str, float] = {}
        pass_fail: dict[str, bool] = {}
        
        # Example: Custom Retrieval Keyword Metric
        if case.expected_evidence_keywords:
            keyword_match = self._check_keywords(response.context, case.expected_evidence_keywords)
            scores["retrieval_keyword"] = 1.0 if keyword_match else 0.0
            pass_fail["retrieval_keyword"] = keyword_match
            
        # Example: Latency Metric
        scores["latency"] = response.latency_ms
        pass_fail["latency"] = response.latency_ms < 1000 # Example threshold
        
        # Note: Deepeval metrics would be calculated here using 
        # deepeval.metrics.AnswerRelevancy().measure(...)
        
        return EvalResult(
            case_id=case.id,
            question=case.question,
            tier=case.tier,
            agent_response=response,
            scores=scores,
            pass_fail=pass_fail
        )

    def _check_keywords(self, contexts: list[str], keywords: list[str]) -> bool:
        """Check if ALL keywords exist in ANY single chunk."""
        for chunk in contexts:
            chunk_lower = chunk.lower()
            if all(kw.lower() in chunk_lower for kw in keywords):
                return True
        return False

    async def run_batch(self, cases: list[TestCase]) -> list[EvalResult]:
        tasks = [self.evaluate_case(c) for c in cases]
        return await asyncio.gather(*tasks)




# In evaluator.py
from .metrics import calculate_deepeval_metrics, _check_keywords

class Evaluator:
    # ... __init__ ...

    async def evaluate_case(self, case: TestCase) -> EvalResult:
        response = await self.agent.ask(case.question)
        
        scores: dict[str, float] = {}
        pass_fail: dict[str, bool] = {}

        # 1. Retriever Evaluation (Always runs)
        if case.expected_evidence_keywords:
            keyword_match = self._check_keywords(response.context, case.expected_evidence_keywords)
            scores["retrieval_keyword"] = 1.0 if keyword_match else 0.0
            pass_fail["retrieval_keyword"] = keyword_match
        
        # 2. Generator Evaluation (Only if mode is FULL)
        if case.scoring_mode == ScoringMode.FULL:
            deep_scores = calculate_deepeval_metrics(
                question=case.question,
                actual_output=response.actual_answer,
                retrieval_context=response.context,
                expected_output=case.expected_answer
            )
            scores.update(deep_scores)
            
            # Simple pass/fail for DeepEval metrics based on their thresholds
            for k, v in deep_scores.items():
                threshold = 0.7 if "relevancy" in k or "faithfulness" in k else 0.5
                pass_fail[k] = v >= threshold

        # 3. Latency
        scores["latency_ms"] = response.latency_ms
        pass_fail["latency_ms"] = response.latency_ms < 2000 # Example threshold

        return EvalResult(
            case_id=case.id,
            question=case.question,
            tier=case.tier,
            agent_response=response,
            scores=scores,
            pass_fail=pass_fail
        )