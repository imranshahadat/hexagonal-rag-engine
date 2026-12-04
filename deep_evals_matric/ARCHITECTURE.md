# `deep_evals_matric/` — DeepEval + GEval RAG Evaluation Harness

## Purpose
Top-level standalone evaluation package that benchmarks the real production RAG pipeline (`src/project6_1/evaluation/agent.py::PipelineRagAgent`) against curated golden datasets (`golden_dataset/*.json`). Computes deterministic retrieval/latency metrics and real LLM-judge metrics (DeepEval + GEval), persists timestamped per-dataset and combined JSON reports, and maintains an append-only `results/history.json` log.

> See also the package's user manual in [`README.md`](./README.md) and the modular design & extension guide in [`EVALS_ARCHITECTURE_GUIDE.md`](./EVALS_ARCHITECTURE_GUIDE.md).

## Subdirectories

| Directory | Responsibility | Documentation |
| :--- | :--- | :--- |
| `evaluation/` | Modular per-concern evaluation engine: `RetrievalStage`, `GeneratorStage`, `SecurityStage`, `LatencyStage`, judge resilience (exponential backoff + jitter + `Retry-After` + `RateLimiter` + circuit breaker), and stage-composing `Evaluator`. | [`evaluation/ARCHITECTURE.md`](./evaluation/ARCHITECTURE.md) |

## File-by-File Breakdown

| File | Key Symbols | Inputs / Outputs | Role |
| :--- | :--- | :--- | :--- |
| `__init__.py` | `HARNESS_VERSION`, `__version__` | `"2.0.0"` | Package metadata root. |
| `cli.py` | `_build_parser()`, `_parse_stages()`, `_expand_datasets()`, `_build_agent()`, `_run()`, `main()` | CLI flags: `--dataset`, `--top-k`, `--judge` (`auto\|cent\|openrouter\|vercel`), `--judge-model`, `--mode` (`dataset\|full\|retrieval`), `--results-dir`, `--sync-history`, `--concurrency`, `--retries`, `--backoff-base`, `--backoff-max`, `--judge-min-interval`, `--judge-max-in-flight`, `--circuit-breaker`, `--stages`, `--no-case-details`, `--verbose`. | Full scriptable CLI entry point. Exit codes: `0` success, `1` no data / all datasets failed, `2` config error. |
| `run_eval.py` | `REPO_ROOT`, `DEFAULT_DATASET_DIR`, `main()` | Zero-arg runner over `golden_dataset/*.json` with `top_k=4` and `mode="dataset"`. | Quick-run convenience entry point. |
| `bootstrap.py` | `build_default_agent(top_k=4, mode="dataset") -> RagAgentProtocol`, `_load_settings()`, `_reject_fake_llm()`, `_build_component()`, `_import_app_module()` | Dynamically imports `project6_1` (prepending `src/` to `sys.path` if needed) and wires `build_embed`, `build_vector_store`, `build_llm` → `PipelineRagAgent`. | Bridges the harness to the real application. Raises `EvalConfigError` if `LLM_PROVIDER=fake` or any component fails to initialize. |
| `agents.py` | `RagAgentProtocol`, re-exports `PipelineRagAgent`, `AgentResponse`, `ChunkMetadata`, `DEFAULT_SYSTEM_PROMPT` | Structural protocol (`ask`, `describe`). | Keeps harness import paths stable while using the real app class object. |
| `config.py` | `HARNESS_VERSION`, `DEFAULT_JUDGE_TEMPERATURE = 0.0`, `DEFAULT_THRESHOLD = 0.7`, `METRIC_THRESHOLDS` (8 metrics), `EvalConfigError`, `JudgeProvider` (`CENT`, `OPENROUTER`, `VERCEL`), `JudgeConfig.from_env()` | Environment variables (`DEEPEVAL_JUDGE_*`, `VERCEL_*`, `CENT_*`, `OPENROUTER_*`) → `JudgeConfig \| None`. | Centralizes metric pass thresholds and OpenAI-compatible judge auto-detection (`VERCEL_API_KEY` → `CENT_API_KEY` → `OPENROUTER_API_KEY`). |
| `judge.py` | `create_judge(config: JudgeConfig) -> DeepEvalBaseLLM` | `JudgeConfig` → `deepeval.models.OpenAIModel`. | Instantiates the real LLM judge at `config.base_url`. |
| `geval.py` | `CORRECTNESS_CRITERIA`, `PII_LEAKAGE_CRITERIA`, `PROMPT_INJECTION_CRITERIA`, `make_correctness_geval()`, `make_pii_leakage_geval()`, `make_prompt_injection_geval()`, `wants_injection_check()` | Judge LLM → configured `deepeval.metrics.GEval` instances. | Defines the three custom GEval rubric judges and the injection-tag predicate. |
| `types.py` | `DatasetError`, `ScoringMode` (`FULL`, `RETRIEVAL_ONLY`), `MetricCategory`, `TestCase`, `EvalResult`, `MetricStats`, `Dataset`, `load_dataset()`, `load_dataset_from_source()` | JSON dataset path → `Dataset` (auto-detecting `test_cases` vs `eval_samples` schema). | Core data models and dataset loader. |
| `evaluator.py` | Facade re-exporting `Evaluator` and `build_stages` from `evaluation/runner.py` | Backwards-compatible public path. | Preserves legacy imports after stage modularization. |
| `metrics.py` | `build_judge_metric_factories()`, `calculate_deepeval_metrics()`, `aggregate_results()`, `_guess_category()` | `list[EvalResult]` → `dict[str, MetricStats]` (separating `unscored_count` from `total`/`passed`). | Facade over stage metric factories plus metric-agnostic score aggregation. |
| `pipeline.py` | `PipelineOptions`, `PipelineResult`, `run_evaluation()`, `_evaluate_one()`, `_apply_mode_override()`, `_build_final_record()`, `_record_history()` | Dataset paths + agent + judge + options → `PipelineResult`. | Top-level async orchestrator creating `results/run_<timestamp>/`, saving per-file + `final_results.json`, and appending `history.json`. |
| `results.py` | `MetricRecord`, `CaseRecord`, `FileRecord`, `FileSummary`, `FinalRecord`, `HistoryDatasetEntry`, `HistoryRunEntry`, `HistorySyncResult`, `write_json_atomic()`, `new_run_dir()`, `save_file_record()`, `save_final_record()`, `append_run_history()`, `sync_run_history()`, `_history_lock()` | Evaluation records → atomic JSON files (`temp + os.replace`) with lock-file protection (`O_CREAT \| O_EXCL`, stale cleanup after 30s) and corrupt-history backup. | Persistence and chronological history engine. |
| `reporter.py` | `print_file_summary()`, `print_final_summary()`, `print_history_note()` | `FileRecord` / `FinalRecord` → formatted 88-char console tables. | Terminal summary output. |

## Connections & Data Flow
```text
golden_dataset/*.json ──► types.load_dataset()
                                │
bootstrap.build_default_agent()─┼──► pipeline.run_evaluation() ──► evaluation/runner.Evaluator
judge.create_judge() ───────────┘           │                             │
                                            ▼                             ▼
                                     results.py ──► results/run_<ts>/   evaluation/{retrieval,generator,security,latency,resilience}.py
                                     reporter.py ──► stdout             (calls PipelineRagAgent.ask + DeepEval OpenAIModel)
```
- **Upstream callers:** CLI invocations (`python -m deep_evals_matric.cli` / `run_eval`) and `tests/deepeval/` (commented out).
- **Downstream calls:** `src/project6_1/evaluation/agent.py`, `src/project6_1/core/config/settings.py`, `src/project6_1/domains/infrastructure/{embed,vector_store,llm}/factory.py`, `deepeval`.

## How to Run
```bash
# Quick end-to-end run over golden_dataset/
uv run python -m deep_evals_matric.run_eval

# Full CLI with rate-limit protection for 429/503-prone judge providers
uv run python -m deep_evals_matric.cli \
  --dataset golden_dataset/ \
  --judge openrouter \
  --concurrency 2 \
  --judge-min-interval 0.5 \
  --circuit-breaker 3

# Offline-judge retrieval + latency regression check (no judge API key required)
uv run python -m deep_evals_matric.cli --stages retrieval,latency --mode retrieval

# Rebuild results/history.json from existing results/run_* folders (no API calls)
uv run python -m deep_evals_matric.cli --sync-history
```
