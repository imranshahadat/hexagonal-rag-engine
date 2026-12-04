---
name: rag-evals
description: >-
  Use when running, debugging, or extending the DeepEval + GEval RAG evaluation
  harness (`deep_evals_matric/`), `PipelineRagAgent` (`src/project6_1/evaluation/`),
  judge providers, deterministic or LLM-based metrics, golden datasets, or
  429/503 resilience policies in `llm_fabric_errors`.
---

# Skill: Modular RAG Evaluation Harness (`deep_evals_matric` & `project6_1.evaluation`)

## Exact Files Owned by This Workflow

- **SUT Adapter (Real App Pipeline):** `src/project6_1/evaluation/{agent,bootstrap}.py` (`PipelineRagAgent`, `AgentResponse`, `ChunkMetadata`, `build_pipeline_agent`)
- **Harness Wiring & CLI:** `deep_evals_matric/{cli,run_eval,bootstrap,agents,pipeline,types,results,reporter,metrics,evaluator}.py`
- **Judge & Threshold Config:** `deep_evals_matric/{config,judge,geval}.py`
- **Modular Stage Engine:** `deep_evals_matric/evaluation/{base,retrieval,generator,security,latency,resilience,runner}.py`
- **Datasets & Outputs:** `golden_dataset/{Golden_Retriver,afghanistan_caac_s_2026_728_eval}.json`, `results/{history.json,run_*/}`
- **Full Design Doc:** `deep_evals_matric/EVALS_ARCHITECTURE_GUIDE.md`

## Exact Checklists

### 1. Add a New LLM-as-a-Judge Provider
- **OpenAI-compatible endpoint (Groq, Together, vLLM, LiteLLM):**
  1. `deep_evals_matric/config.py`: Add enum member to `JudgeProvider` and entries to `_DEFAULT_MODELS`, `_DEFAULT_BASE_URLS`, `_API_KEY_ENVS`, `_BASE_URL_ENVS`, `_MODEL_ENVS` (and optionally `_PROVIDER_KEY_ENVS` for `--judge auto`).
  2. `deep_evals_matric/cli.py`: Add to `_JUDGE_CHOICES` (or derive from `JudgeProvider`).
  3. Zero changes needed in `judge.py`, `geval.py`, or `evaluation/*`.
- **Native non-OpenAI SDK (Anthropic, Gemini):**
  1. Complete step 1–2 above (`_DEFAULT_BASE_URLS[provider] = None`).
  2. In `deep_evals_matric/judge.py`, implement a `DeepEvalBaseLLM` subclass (`load_model`, `generate`, `a_generate`, `get_model_name`) and dispatch via a `JUDGE_REGISTRY: dict[JudgeProvider, Callable[[JudgeConfig], DeepEvalBaseLLM]]`.
  3. Note: `evaluation/resilience.py` already retries HTTP `529` and `"overloaded"`.

### 2. Add a Deterministic (Offline, Zero-Cost) Metric or Stage
1. `deep_evals_matric/config.py`: Add threshold to `METRIC_THRESHOLDS` (if lower-is-better, also add key to `LOWER_IS_BETTER` in `evaluation/base.py`).
2. Implement pure scorer function inside an existing stage (e.g., `evaluation/retrieval.py` **before** the `judge_ready` check!) OR create `evaluation/<stage>.py` implementing `EvalStage` (`name`, `uses_judge=False`, `judge_ready=True`, `async run()`, `preflight()`).
3. If creating a new stage, register it in `evaluation/runner.py` (`STAGE_NAMES` + `build_stages()`).
4. Verify category mapping in `deep_evals_matric/metrics.py::_guess_category()`.

### 3. Add an LLM-as-a-Judge / GEval Metric
1. `deep_evals_matric/config.py`: Add threshold to `METRIC_THRESHOLDS`.
2. For custom rubrics: add criteria + `make_<name>_geval(judge)` (with `async_mode=True`) in `deep_evals_matric/geval.py`.
3. Register `(SCORE_KEY, factory)` in `build_{retrieval,generator,security}_metric_factories()` inside `evaluation/{retrieval,generator,security}.py`. (Automatically wired into `preflight()`, `resilience.run_metric_factories()`, `metrics.py`, `results.py`, and `reporter.py`.)
4. Test offline by injecting `metric_factories=[(key, lambda: FakeMetric(...))]` into the stage.

## Key Invariants & Gotchas

- **Never evaluate `LLM_PROVIDER=fake`:** Both `src/project6_1/evaluation/bootstrap.py` and `deep_evals_matric/bootstrap.py` intentionally reject `fake`.
- **Unscored ≠ 0% pass rate:** Metric init/runtime errors go into `EvalResult.errors` and `MetricStats.unscored_count`, never lowering `average_score` or `pass_rate`.
- **429/503/529 protection:** Tune `--concurrency`, `--judge-min-interval`, `--judge-max-in-flight`, `--backoff-base`, `--backoff-max`, and `--circuit-breaker` (`0` disables breaker).
- **Commented-out files:** `tests/deepeval/{conftest,test_llm_quality,test_rag_evaluations}.py` and `scripts/validate_golden_cases.py` are currently commented out.
- **Security gap to note:** `PipelineRagAgent._build_messages()` does not currently call `core/security/guard.py::sanitize_chunks()` or `redact_secrets()` (unlike `scripts/chat.py`).

## Verification Commands

```bash
# Offline-judge retrieval + latency check (real Qdrant + embed, zero judge cost)
uv run python -m deep_evals_matric.cli --stages retrieval,latency --mode retrieval

# Full run with rate-limit safety
uv run python -m deep_evals_matric.cli --concurrency 2 --judge-min-interval 0.5 --circuit-breaker 3

# Rebuild results/history.json without API calls
uv run python -m deep_evals_matric.cli --sync-history

# Lint & strict type check
uv run ruff check deep_evals_matric
uv run pyright deep_evals_matric
```
