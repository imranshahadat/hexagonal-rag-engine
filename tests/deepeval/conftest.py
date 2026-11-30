# """Real-pipeline fixtures for the DeepEval evaluation tests.

# No mocks and no DeepEval-generated text: the agent under test is the actual
# ``PipelineRagAgent`` imported from the application source
# (``project6_1.evaluation``), wired with the real settings from the project
# ``.env``:

# - **Qdrant** vector store (``build_vector_store``) holding the ingested
#   documents — the source of ``retrieval_context``;
# - **CachedEmbed**-wrapped embedding provider (``build_embed``) for the
#   question embedding;
# - the configured chat LLM (``build_llm`` — e.g. ``VercelRouterLLM``) that
#   writes ``actual_output``;
# - the DeepEval **LLM judge** from the harness (``JudgeConfig.from_env`` +
#   ``create_judge``: CENT / OpenRouter / Vercel AI Gateway).

# Every test pulls its question from a golden dataset in ``golden_dataset/``
# (``Golden_Retriver.json`` for retrieval quality, the ``eval_samples`` set for
# generation quality) and calls the real agent before asserting metrics.

# Fixtures in ``tests/conftest.py`` disable ``.env`` loading for hermetic unit
# tests; this suite re-enables it because evaluation *is* the real environment.
# Set ``EVAL_MAX_CASES`` (integer, 0 = all) to cap how many golden cases run.
# """

# from __future__ import annotations

# import os
# import sys
# from collections.abc import Awaitable, Callable
# from pathlib import Path

# import pytest
# from deepeval.models import DeepEvalBaseLLM
# from deepeval.test_case import LLMTestCase

# # Make the harness package and the application source importable regardless
# # of how pytest was invoked (repo root and src/ on sys.path).
# REPO_ROOT = Path(__file__).resolve().parents[2]
# for _path in (str(REPO_ROOT), str(REPO_ROOT / "src")):
#     if _path not in sys.path:
#         sys.path.insert(0, _path)

# from deep_evals_matric.config import EvalConfigError, JudgeConfig
# from deep_evals_matric.judge import create_judge
# from deep_evals_matric.types import AgentResponse, TestCase, load_dataset

# from project6_1.core.config.settings import AppSettings, LLMProviderEnum
# from project6_1.evaluation import PipelineRagAgent, build_pipeline_agent

# ENV_FILE = REPO_ROOT / ".env"
# GOLDEN_DIR = REPO_ROOT / "golden_dataset"
# #: Retriever-focused golden set (questions + evidence keywords, no LLM answers).
# RETRIEVER_DATASET = GOLDEN_DIR / "Golden_Retriver.json"
# #: Generator-focused golden set (questions + golden answers, judge-scored).
# GENERATOR_DATASET = GOLDEN_DIR / "afghanistan_caac_s_2026_728_eval.json"


# def _load_cases(path: Path) -> list[TestCase]:
#     """Load a golden dataset, capped by ``EVAL_MAX_CASES`` when set."""
#     cases = load_dataset(path).cases
#     cap = int(os.getenv("EVAL_MAX_CASES", "0") or 0)
#     return cases[:cap] if cap > 0 else cases


# _RETRIEVER_CASES = _load_cases(RETRIEVER_DATASET)
# _GENERATOR_CASES = _load_cases(GENERATOR_DATASET)


# @pytest.fixture(scope="session")
# def eval_settings() -> AppSettings:
#     """Real application settings from the project ``.env``."""
#     if not ENV_FILE.exists():
#         pytest.skip(
#             f"No .env at {ENV_FILE} — evaluation tests run the real pipeline and "
#             "need Qdrant / embed / LLM settings (copy example.env and fill in keys)."
#         )
#     # tests/conftest.py turns .env loading off for unit tests; evaluation
#     # tests ARE the real environment, so re-enable it for this suite only.
#     original = AppSettings.model_config.get("env_file")
#     AppSettings.model_config["env_file"] = str(ENV_FILE)
#     try:
#         settings = AppSettings()
#     finally:
#         AppSettings.model_config["env_file"] = original
#     if settings.llm_provider is LLMProviderEnum.FAKE:
#         pytest.skip(
#             "LLM_PROVIDER=fake would evaluate scripted answers, not the real "
#             "pipeline; set a real provider in .env."
#         )
#     return settings


# @pytest.fixture(scope="session")
# def rag_agent(eval_settings: AppSettings) -> PipelineRagAgent:
#     """The real pipeline: CachedEmbed -> Qdrant -> configured chat LLM."""
#     try:
#         return build_pipeline_agent(eval_settings)
#     except Exception as exc:
#         pytest.skip(
#             "Real pipeline unavailable — check Qdrant URL/collection and provider "
#             f"keys in .env ({type(exc).__name__}: {exc})"
#         )


# @pytest.fixture(scope="session")
# def judge() -> DeepEvalBaseLLM:
#     """The harness's LLM judge (CENT / OpenRouter / Vercel), else skip."""
#     try:
#         config = JudgeConfig.from_env()
#     except EvalConfigError as exc:
#         pytest.skip(f"LLM judge misconfigured: {exc}")
#     if config is None:
#         pytest.skip(
#             "No LLM judge configured — set OPENROUTER_API_KEY, VERCEL_API_KEY, "
#             "CENT_API_KEY or DEEPEVAL_JUDGE_API_KEY; judge-based metrics skipped."
#         )
#     return create_judge(config)


# @pytest.fixture(scope="session")
# def run_real_case(rag_agent: PipelineRagAgent) -> Callable[..., Awaitable[AgentResponse]]:
#     """Call the REAL agent: embed the question, retrieve, generate.

#     Returns an async helper so each test can pass its golden question through
#     the deployed pipeline and capture the actual contexts and answer.
#     """

#     async def _run(question: str, *, skip_generation: bool = False) -> AgentResponse:
#         response = await rag_agent.ask(question, skip_generation=skip_generation)
#         if response.error:
#             pytest.fail(f"real pipeline failed for {question!r}: {response.error}")
#         return response

#     return _run


# @pytest.fixture(scope="session")
# def make_llm_test_case() -> Callable[..., LLMTestCase]:
#     """Populate an ``LLMTestCase`` from REAL pipeline output + golden data.

#     ``retrieval_context`` carries the chunks returned by the real Qdrant
#     store via the agent; ``context`` mirrors them so metrics that require
#     ``context`` (e.g. ``HallucinationMetric``) work unchanged; ``expected_output``
#     is the golden dataset answer.
#     """

#     def _make(
#         *,
#         question: str,
#         actual_output: str,
#         retrieval_context: list[str],
#         expected_output: str | None = None,
#     ) -> LLMTestCase:
#         return LLMTestCase(
#             input=question,
#             actual_output=actual_output,
#             retrieval_context=list(retrieval_context),
#             context=list(retrieval_context),
#             expected_output=expected_output,
#         )

#     return _make


# @pytest.fixture(
#     scope="session",
#     params=_RETRIEVER_CASES,
#     ids=[case.id for case in _RETRIEVER_CASES],
# )
# def retrieval_case(request: pytest.FixtureRequest) -> TestCase:
#     """One question (and evidence keywords) from ``Golden_Retriver.json``."""
#     case: TestCase = request.param
#     return case


# @pytest.fixture(
#     scope="session",
#     params=_GENERATOR_CASES,
#     ids=[case.id for case in _GENERATOR_CASES],
# )
# def generator_case(request: pytest.FixtureRequest) -> TestCase:
#     """One question (and golden answer) from the generator eval dataset."""
#     case: TestCase = request.param
#     return case
