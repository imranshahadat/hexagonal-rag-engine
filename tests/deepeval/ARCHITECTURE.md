# `tests/deepeval/` — Pytest DeepEval Suite (Currently Commented Out)

## Purpose
Designed to run DeepEval RAG and LLM quality assertions inside `pytest` against the **real** `PipelineRagAgent` (`src/project6_1/evaluation/`) and real `golden_dataset/*.json` cases (using real Qdrant, real `CachedEmbed`, real chat LLM, and real DeepEval judge).

> **Current Status:** Every line in all three files (`conftest.py`, `test_llm_quality.py`, `test_rag_evaluations.py`) is currently commented out (`# ...`), so `pytest tests/` collects `0` tests from this folder. Active evaluations currently run via the CLI harness (`python -m deep_evals_matric.cli` or `python -m deep_evals_matric.run_eval`).

## File-by-File Breakdown

| File | Intended Symbols (Commented Out) | Intended Role |
| :--- | :--- | :--- |
| `conftest.py` | `judge`, `pipeline_agent`, `run_real_case`, `make_llm_test_case`, `retrieval_case` (parametrized from `Golden_Retriver.json`), `generator_case` (parametrized from `afghanistan_caac_s_2026_728_eval.json`); supports `EVAL_MAX_CASES` cap | Re-enables `.env` loading (overriding `tests/conftest.py`), wires `build_pipeline_agent()` + `JudgeConfig.from_env()` / `create_judge()`, and builds `LLMTestCase` objects from real pipeline outputs. |
| `test_llm_quality.py` | Quality/safety test classes using `AnswerRelevancyMetric`, `BiasMetric`, `ToxicityMetric`, `make_pii_leakage_geval`, `make_completeness_geval`, `make_clarity_geval` | Evaluates generator quality, safety, PII leakage, completeness, and clarity on `generator_case` items. |
| `test_rag_evaluations.py` | Retrieval tests (keyword evidence, contextual relevancy, contextual precision with `skip_generation=True`) and generation tests (faithfulness, answer relevancy, `HallucinationMetric`, `TestCustomGEval` via `make_correctness_geval`) | Splits diagnosis between retrieval regressions (`Golden_Retriver.json`) and generation regressions (`afghanistan_caac_s_2026_728_eval.json`). |

## Connections & Data Flow
- **Upstream callers:** `pytest` (when uncommented and real `.env` + judge keys are set).
- **Downstream calls (when active):** `src/project6_1/evaluation/`, `deep_evals_matric/{config,geval,judge,types}.py`, `golden_dataset/*.json`, `deepeval`.

## How to Run
```bash
# Currently collects 0 tests because all 3 files are commented out:
uv run pytest tests/deepeval -v

# To run the active real-pipeline DeepEval evaluations today, use the CLI harness:
uv run python -m deep_evals_matric.run_eval
```
