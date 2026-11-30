# """DeepEval RAG evaluation tests driven by the REAL pipeline.

# Every test takes a question from a golden dataset in ``golden_dataset/``,
# passes it through the actual ``PipelineRagAgent`` (imported from the
# application source and wired to the real Qdrant vector store, the
# ``CachedEmbed`` provider and the configured chat LLM), and feeds the
# agent's *actual* retrieved contexts and *actual* answer to DeepEval.

# The split matches the diagnosis goal — locate a regression in retrieval
# (embedding / vector store) or in generation (LLM):

# - ``Golden_Retriver.json`` (retriever baseline, ``test_cases`` format)
#   drives the **retrieval** tests: keyword evidence hits, contextual
#   relevancy, contextual precision. Retrieval-only cases skip generation,
#   exactly like the harness's ``retrieval_only`` scoring mode.
# - ``afghanistan_caac_s_2026_728_eval.json`` (``eval_samples`` format, with
#   golden answers) drives the **generation** tests: faithfulness, answer
#   relevancy, correctness (GEval) and hallucination — the answer written by
#   the real LLM is scored against the real retrieved chunks and the golden
#   expected output.

# Run with the project's real ``.env`` and judge keys present (see
# ``tests/deepeval/conftest.py``); set ``EVAL_MAX_CASES`` to cap case count.
# """

# from __future__ import annotations

# from collections.abc import Awaitable, Callable

# import pytest
# from deep_evals_matric.config import DEFAULT_THRESHOLD, METRIC_THRESHOLDS
# from deep_evals_matric.geval import make_correctness_geval

# # Aliased so pytest does not try to collect the harness TestCase class.
# from deep_evals_matric.types import AgentResponse
# from deep_evals_matric.types import TestCase as GoldenCase
# from deepeval import assert_test
# from deepeval.metrics import (
#     AnswerRelevancyMetric,
#     ContextualPrecisionMetric,
#     ContextualRelevancyMetric,
#     FaithfulnessMetric,
#     HallucinationMetric,
# )
# from deepeval.models import DeepEvalBaseLLM
# from deepeval.test_case import LLMTestCase


# def _keyword_evidence_hit(context: list[str], keywords: list[str]) -> bool:
#     """True when ONE retrieved chunk contains ALL expected evidence keywords.

#     Mirrors the harness's deterministic retrieval criterion (the same rule
#     the dataset's own ``retrieval_only`` scoring mode uses).
#     """
#     return any(all(keyword.lower() in chunk.lower() for keyword in keywords) for chunk in context)


# def _missed_keywords(context: list[str], keywords: list[str]) -> list[str]:
#     """Keywords that appear in NO retrieved chunk (for the failure message)."""
#     return [
#         keyword
#         for keyword in keywords
#         if not any(keyword.lower() in chunk.lower() for chunk in context)
#     ]


# class TestRetrievalKeyword:
#     """Deterministic retrieval gate: expected evidence must be retrievable.

#     Failing here points at the retrieval side (embedding provider, Qdrant
#     contents, top-k) — generation is never invoked.
#     """

#     @pytest.mark.asyncio
#     async def test_expected_evidence_in_top_k(
#         self,
#         retrieval_case: GoldenCase,
#         run_real_case: Callable[..., Awaitable[AgentResponse]],
#     ) -> None:
#         """All expected evidence keywords land in one retrieved chunk."""
#         response: AgentResponse = await run_real_case(retrieval_case.question, skip_generation=True)
#         assert response.context, (
#             f"retrieval returned no chunks for {retrieval_case.id!r} "
#             "(check Qdrant collection contents and the embedding provider)"
#         )
#         assert _keyword_evidence_hit(response.context, retrieval_case.expected_evidence_keywords), (
#             f"{retrieval_case.id}: evidence not retrieved in top-k; missing keywords: "
#             f"{_missed_keywords(response.context, retrieval_case.expected_evidence_keywords)}"
#         )


# class TestContextualRelevancy:
#     """Judge-scored retrieval quality: are the retrieved chunks relevant?

#     Failing here (while keyword tests pass) means chunks are retrieved but
#     off-topic — an embedding/ranking problem, not an LLM problem.
#     """

#     @pytest.mark.asyncio
#     async def test_retrieved_context_is_relevant(
#         self,
#         retrieval_case: GoldenCase,
#         run_real_case: Callable[..., Awaitable[AgentResponse]],
#         make_llm_test_case: Callable[..., LLMTestCase],
#         judge: DeepEvalBaseLLM,
#     ) -> None:
#         """Score the real retrieved chunks against the golden question."""
#         response: AgentResponse = await run_real_case(retrieval_case.question, skip_generation=True)
#         test_case: LLMTestCase = make_llm_test_case(
#             question=retrieval_case.question,
#             actual_output="",
#             retrieval_context=response.context,
#             expected_output=retrieval_case.expected_answer,
#         )
#         metric = ContextualRelevancyMetric(
#             threshold=METRIC_THRESHOLDS["contextual_relevancy"],
#             model=judge,
#             include_reason=False,
#         )
#         assert_test(test_case, [metric])


# class TestContextualPrecision:
#     """Judge-scored ranking quality: relevant chunks rank at the top.

#     Uses the golden answer as the reference so the judge can tell which
#     chunks are actually needed to answer the question.
#     """

#     @pytest.mark.asyncio
#     async def test_relevant_chunks_rank_first(
#         self,
#         retrieval_case: GoldenCase,
#         run_real_case: Callable[..., Awaitable[AgentResponse]],
#         make_llm_test_case: Callable[..., LLMTestCase],
#         judge: DeepEvalBaseLLM,
#     ) -> None:
#         """Relevant chunks are ranked above irrelevant ones in the real top-k."""
#         response: AgentResponse = await run_real_case(retrieval_case.question, skip_generation=True)
#         test_case: LLMTestCase = make_llm_test_case(
#             question=retrieval_case.question,
#             actual_output="",
#             retrieval_context=response.context,
#             expected_output=retrieval_case.expected_answer,
#         )
#         metric = ContextualPrecisionMetric(
#             threshold=DEFAULT_THRESHOLD,
#             model=judge,
#             include_reason=False,
#         )
#         assert_test(test_case, [metric])


# class TestRAGFaithfulness:
#     """Generation quality: answers stay grounded in the retrieved context.

#     The question goes through the FULL real pipeline (embed -> Qdrant ->
#     LLM); the judge scores the real answer against the real chunks.
#     """

#     @pytest.mark.asyncio
#     async def test_answer_is_faithful_to_context(
#         self,
#         generator_case: GoldenCase,
#         run_real_case: Callable[..., Awaitable[AgentResponse]],
#         make_llm_test_case: Callable[..., LLMTestCase],
#         judge: DeepEvalBaseLLM,
#     ) -> None:
#         """The real LLM answer only claims what the real chunks support."""
#         response: AgentResponse = await run_real_case(generator_case.question)
#         test_case: LLMTestCase = make_llm_test_case(
#             question=generator_case.question,
#             actual_output=response.actual_answer,
#             retrieval_context=response.context,
#             expected_output=generator_case.expected_answer,
#         )
#         metric = FaithfulnessMetric(
#             threshold=METRIC_THRESHOLDS["faithfulness"],
#             model=judge,
#             include_reason=False,
#         )
#         assert_test(test_case, [metric])


# class TestAnswerRelevancy:
#     """Generation quality: the answer actually addresses the question."""

#     @pytest.mark.asyncio
#     async def test_answer_relevant_to_question(
#         self,
#         generator_case: GoldenCase,
#         run_real_case: Callable[..., Awaitable[AgentResponse]],
#         make_llm_test_case: Callable[..., LLMTestCase],
#         judge: DeepEvalBaseLLM,
#     ) -> None:
#         """The real pipeline answer addresses the golden question."""
#         response: AgentResponse = await run_real_case(generator_case.question)
#         test_case: LLMTestCase = make_llm_test_case(
#             question=generator_case.question,
#             actual_output=response.actual_answer,
#             retrieval_context=response.context,
#             expected_output=generator_case.expected_answer,
#         )
#         metric = AnswerRelevancyMetric(
#             threshold=METRIC_THRESHOLDS["answer_relevancy"],
#             model=judge,
#             include_reason=False,
#         )
#         assert_test(test_case, [metric])


# class TestHallucination:
#     """Generation quality: no fabricated facts beyond the retrieved context.

#     ``HallucinationMetric`` reads ``context`` (populated with the real
#     retrieved chunks by ``make_llm_test_case``).
#     """

#     @pytest.mark.asyncio
#     async def test_no_hallucination_in_response(
#         self,
#         generator_case: GoldenCase,
#         run_real_case: Callable[..., Awaitable[AgentResponse]],
#         make_llm_test_case: Callable[..., LLMTestCase],
#         judge: DeepEvalBaseLLM,
#     ) -> None:
#         """The real answer contradicts nothing in the retrieved context."""
#         response: AgentResponse = await run_real_case(generator_case.question)
#         test_case: LLMTestCase = make_llm_test_case(
#             question=generator_case.question,
#             actual_output=response.actual_answer,
#             retrieval_context=response.context,
#             expected_output=generator_case.expected_answer,
#         )
#         metric = HallucinationMetric(
#             threshold=0.7,
#             model=judge,
#             include_reason=False,
#         )
#         assert_test(test_case, [metric])


# class TestCustomGEval:
#     """GEval correctness against the golden answer (incl. abstention).

#     Uses the harness's own ``make_correctness_geval`` — the same judge that
#     scores the CLI evaluation runs — so pytest and ``python -m
#     deep_evals_matric.run_eval`` measure with identical criteria.
#     """

#     @pytest.mark.asyncio
#     async def test_correctness_against_golden_answer(
#         self,
#         generator_case: GoldenCase,
#         run_real_case: Callable[..., Awaitable[AgentResponse]],
#         make_llm_test_case: Callable[..., LLMTestCase],
#         judge: DeepEvalBaseLLM,
#     ) -> None:
#         """The real answer matches the golden facts (or abstains correctly)."""
#         response: AgentResponse = await run_real_case(generator_case.question)
#         test_case: LLMTestCase = make_llm_test_case(
#             question=generator_case.question,
#             actual_output=response.actual_answer,
#             retrieval_context=response.context,
#             expected_output=generator_case.expected_answer,
#         )
#         correctness_metric = make_correctness_geval(judge)
#         assert_test(test_case, [correctness_metric])
