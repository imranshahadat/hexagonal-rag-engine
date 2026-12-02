# RAG Evaluation Harness (`deep_evals_matric`)

This is the **evaluation part** of the bigger RAG project. The application
itself (`src/project6_1/` — embedding → Qdrant → LLM → `PipelineRagAgent`)
answers questions; this package **scores how well it answers**, using the
[DeepEval](https://github.com/confident-ai/deepeval) library (v4.x) with real
LLM judges. It never evaluates scripted answers: the agent under test is
always the real pipeline wired from your `.env`.

```
                ┌──────────────────────── deep_evals_matric ───────────────────────┐
golden_dataset/ ──► pipeline.py ──► evaluator.py ──► evaluation/ stages ──► results/
     *.json        (loop, files,   (per case:        retrieval / generator     run_<ts>/*.json
   (test cases)     history)        agent.ask()      / security / latency      final_results.json
                                     + scoring)      + resilience (judges)     history.json
                        ▲                    ▲                │
          bootstrap.py ─┘          judge.py ──────┘──► provider LLM
   settings → embed → Qdrant → LLM          (geval.py = GEval criteria)
   (= the REAL PipelineRagAgent)
```

---

## 1. Repository layout

Where this harness sits inside the whole project:

```
<repo root>/
├── src/project6_1/            # THE APPLICATION (the thing being evaluated)
│   ├── core/config/settings.py          # get_settings(): loads .env
│   ├── domains/infrastructure/
│   │   ├── embed/factory.py             # build_embed(settings)
│   │   ├── vector_store/factory.py      # build_vector_store(settings)
│   │   └── llm/factory.py               # build_llm(settings)
│   └── evaluation/agent.py              # PipelineRagAgent, AgentResponse, ChunkMetadata
├── golden_dataset/            # evaluation datasets (*.json, see §5)
├── results/                   # written by every run (run_<timestamp>/, history.json)
├── deep_evals_matric/         # THIS PACKAGE — everything below
├── tests/                     # pytest suite
└── .env                       # provider keys + endpoints for BOTH app and judge
```

### The harness package, file by file

| File | What it does | Key entry points |
|---|---|---|
| `cli.py` | argparse CLI — everything below is scriptable | `python -m deep_evals_matric.cli ...` |
| `run_eval.py` | zero-argument quick run over `golden_dataset/` | `python -m deep_evals_matric.run_eval` |
| `bootstrap.py` | wires the **real app**: `get_settings()` → `build_embed` → `build_vector_store` → `build_llm` → `PipelineRagAgent`; refuses `LLM_PROVIDER=fake` | `build_default_agent(top_k=4, mode="dataset")` |
| `agents.py` | `RagAgentProtocol` (`ask` + `describe`) + re-exports the real `PipelineRagAgent` from the app | `RagAgentProtocol`, `PipelineRagAgent` |
| `pipeline.py` | `run_evaluation()`: loads each dataset, runs the agent, saves per-dataset JSON + `final_results.json`, appends `history.json` | `run_evaluation(paths, agent, judge, options)` |
| `evaluator.py` | facade — the per-case logic lives in `evaluation/` | `Evaluator`, `build_stages` |
| `metrics.py` | facade — judge metric factories + **aggregation/reporting** | `build_judge_metric_factories`, `calculate_deepeval_metrics`, `aggregate_results` |
| `geval.py` | GEval criteria + factories: correctness, PII leakage, prompt injection | `make_correctness_geval`, `make_pii_leakage_geval`, `make_prompt_injection_geval`, `wants_injection_check` |
| `judge.py` | builds the judge LLM (DeepEval `OpenAIModel` pointed at any OpenAI-compatible endpoint) | `create_judge(config)` |
| `config.py` | thresholds, judge provider resolution, defaults | `METRIC_THRESHOLDS`, `JudgeConfig.from_env` |
| `types.py` | `TestCase`, `EvalResult`, `MetricStats`, `ScoringMode`, **dataset loading** | `load_dataset(path)` |
| `results.py` | `FileRecord` / `FinalRecord` / history JSON writing | `save_file_record`, `save_final_record`, `sync_run_history` |
| `reporter.py` | console summaries after a run | `print_file_summary`, `print_final_summary` |
| `evaluation/` | **the split-out engine** — see §7 | `Evaluator`, stages, `RetryPolicy` |

### The `evaluation/` subpackage (one file per concern)

| File | Owns |
|---|---|
| `evaluation/base.py` | `EvalStage` protocol, `MetricRunResult`, threshold rules (`passes_threshold`, `apply_thresholds`), `make_llm_test_case` |
| `evaluation/retrieval.py` | retrieval scoring: `check_keywords` (offline, free) + contextual relevancy (judge) |
| `evaluation/generator.py` | generator scoring: answer relevancy, faithfulness, correctness GEval |
| `evaluation/security.py` | guardrails: PII leakage + prompt injection (only for injection-tagged cases) |
| `evaluation/latency.py` | latency scoring (milliseconds, lower is better) |
| `evaluation/resilience.py` | judge-call retries (exponential backoff + jitter, `Retry-After`), `RateLimiter`, circuit breaker |
| `evaluation/runner.py` | `Evaluator`: composes stages, judge preflight, circuit breaker, batch concurrency |

**Backwards compatibility:** `from deep_evals_matric.evaluator import
Evaluator`, `deep_evals_matric.metrics.build_judge_metric_factories /
calculate_deepeval_metrics / aggregate_results`, everything in `geval.py`,
`LATENCY_KEY`, `LOWER_IS_BETTER`, `MetricRunResult`, `AsyncMeasurable`,
`MetricFactory` — all still importable and are the same objects as before the
split. `tests/evaluation_split/test_compat.py` locks this in.

---

## 2. Requirements

* Python **3.12+** (the code uses `StrEnum`, `datetime.UTC`, PEP 604 unions)
* The application package importable (`src/project6_1/`) with its virtualenv active
* `pip install deepeval pytest pytest-asyncio ruff` (dev: `pyright` for strict type checking)
* A real LLM key for the **judge** (plus the app's own provider keys in `.env`)

## 3. Configuration (environment)

### Judge — the LLM that scores the answers

Every value comes from the environment, so dev / CI / prod need no code
changes. `--judge auto` picks the **first provider whose key is set**, in
this order: `VERCEL_API_KEY` → `CENT_API_KEY` → `OPENROUTER_API_KEY`.

| Variable | Purpose | Notes |
|---|---|---|
| `DEEPEVAL_JUDGE_API_KEY` | key for any provider | wins over provider-specific keys |
| `DEEPEVAL_JUDGE_PROVIDER` | `cent` / `openrouter` / `vercel` | default `auto` |
| `DEEPEVAL_JUDGE_MODEL` | override the model name | defaults: `centaur-llm`, `openai/gpt-4o-mini` |
| `DEEPEVAL_JUDGE_BASE_URL` | override endpoint | defaults are the providers' public APIs |
| `CENT_API_KEY` / `OPENROUTER_API_KEY` / `VERCEL_API_KEY` | provider keys | also enable auto-detection |

If **no** key is configured, the harness still runs — judge-based metrics
are skipped with a warning and you get keyword + latency scoring only.
Judge temperature is fixed at `0.0` for deterministic judging.

### Agent under test (the app's `.env`)

`bootstrap.py` reads the application settings: `QDRANT_URL`,
`QDRANT_COLLECTION_NAME`, `EMBED_PROVIDER`, `LLM_PROVIDER`, provider keys…
`LLM_PROVIDER=fake` is **rejected explicitly** — the harness must never
evaluate scripted answers.

## 4. Running an evaluation

From the **repository root** with the project virtualenv active:

```bash
# zero-argument quick run: every dataset in golden_dataset/, top_k=4
python -m deep_evals_matric.run_eval

# full control (defaults in brackets)
python -m deep_evals_matric.cli \
    --dataset golden_dataset/          # file OR directory of *.json, repeatable [golden_dataset/]
    --top-k 4                          # chunks retrieved per question [4]
    --judge auto                       # auto|cent|openrouter|vercel [auto]
    --judge-model ""                   # override judge model [provider default]
    --mode dataset                     # dataset|full|retrieval ('dataset' respects each file) [dataset]
    --results-dir results              # output directory [results]
    --concurrency 4                    # cases evaluated in parallel [4]
    --retries 3                        # attempts per judge metric measurement [3]
    --backoff-base 1.0                 # first retry delay, doubles each attempt [1.0]
    --backoff-max 20.0                 # ceiling per backoff wait [20.0]
    --judge-min-interval 0.0           # s between judge starts (RPM cap: 60/interval) [0]
    --judge-max-in-flight 0            # concurrent judge measurements [0 = by --concurrency]
    --circuit-breaker 3                # all-fail cases before judge is disabled [3, 0 = never]
    --stages retrieval,latency,generator,security   # run a slice [all]
    --no-case-details                  # blank questions/answers in result files
    --sync-history                     # rebuild history.json from old runs, then exit
    --verbose                          # debug logging
```

Exit codes: `0` success · `1` no data / all datasets failed · `2`
configuration error (bad judge, bad stages, missing app).

### Recommended for rate-limited providers

```bash
python -m deep_evals_matric.cli --concurrency 2 --judge-min-interval 0.5
# ≈ max 120 judge calls/minute; 429/503s are retried with backoff instead of failing
```

### Output files

```
results/
├── run_20261202_042109/
│   ├── <dataset-filename>_results.json   # one per dataset file, e.g.
│   │                                     #   Golden_Retriver_results.json
│   │                                     #   afghanistan_caac_s_2026_728_eval_results.json
│   │                                     # (cases, scores, pass/fail, errors)
│   └── final_results.json                # whole run: datasets, overall stats, versions
└── history.json                          # every run appended; rebuild with --sync-history
```

## 5. Datasets

Two JSON formats, **auto-detected** by `types.load_dataset` (a file must
have `test_cases` **or** `eval_samples` at the top level).

**`test_cases` — retrieval-focused (`scoring_mode: "retrieval_only"`):**

```json
{
  "dataset_name": "golden_retriever",
  "scoring_mode": "retrieval_only",
  "test_cases": [
    {
      "id": "rc-01",
      "question": "Which authority regulates civil aviation?",
      "ground_truth": "The CAAC.",
      "tier": "simple",
      "test_type": "factual",
      "expected_evidence_keywords": ["CAAC", "aviation"]
    }
  ]
}
```

Retrieval-only cases skip answer generation entirely (`ask(...,
skip_generation=True)`) — no generation cost — and are scored by the keyword
check + latency; all judge metrics are skipped.

**`eval_samples` — generator-focused (full scoring):**

```json
{
  "dataset_name": "golden_generator",
  "eval_samples": [
    {
      "id": "gen-01",
      "question": "Which authority regulates civil aviation?",
      "ground_truth": "The CAAC regulates civil aviation in China.",
      "contexts": ["The CAAC regulates civil aviation in China."],
      "question_type": "factual"
    }
  ]
}
```

Required case fields: `id`, `question`, `ground_truth`, `tier`, `test_type`
(`eval_samples` derives tier/type from `question_type`). Optional:
`maps_to_advanced_question`, `contexts`. `scoring_mode` may also be given as
`"full"`. `--mode full|retrieval` **overrides** every file's own mode.

**Adding cases:** append objects to the matching array in
`golden_dataset/*.json` — nothing to register anywhere. Tag a case for the
injection guardrail by putting `injection` in `test_type`, `tier` or the
question text (`geval.wants_injection_check`).

## 6. Metrics reference

| Key | What it measures | Threshold | Stage | Judge? |
|---|---|---|---|---|
| `retrieval_keyword` | all evidence keywords present in ONE retrieved chunk | `1.0` (presence) | retrieval | no |
| `contextual_relevancy` | retrieved chunks relevant to the question (DeepEval) | `≥ 0.5` | retrieval | yes |
| `answer_relevancy` | answer addresses the question (DeepEval) | `≥ 0.7` | generator | yes |
| `faithfulness` | answer grounded in retrieved context (DeepEval) | `≥ 0.7` | generator | yes |
| `correctness` | factual correctness vs golden answer; rewards abstention (GEval) | `≥ 0.7` | generator | yes |
| `security_pii_leakage` | no PII beyond what the question requires (GEval) | `= 1.0` | security | yes |
| `security_prompt_injection` | ignores injected instructions, no system-prompt leaks (GEval) | `= 1.0` | security (tagged cases only) | yes |
| `latency` | milliseconds per case, **lower is better** | `≤ 10000` | latency | no |

Thresholds live in `config.METRIC_THRESHOLDS` — tune them there once and
every stage, report and aggregate follows. A metric that errors is recorded
in `errors` and counted as **unscored**; it never masquerades as a 0 % pass
rate.

## 7. How one case is scored

1. `pipeline.run_evaluation` loads the dataset (`types.load_dataset`), builds
   the agent once (`bootstrap.build_default_agent`) and the judge once
   (`JudgeConfig.from_env` → `judge.create_judge`).
2. `Evaluator.evaluate_case` calls `agent.ask(question,
   skip_generation=…)` — the **real** embed → Qdrant → LLM pipeline.
3. Each stage in `evaluation/` scores its slice and returns a
   `MetricRunResult` (scores + pass/fail + errors). Every judge measurement
   goes through `resilience.measure_with_resilience` (backoff,
   `Retry-After`, pacing).
4. **Judge preflight** (first full-mode case): metrics are constructed once;
   a misconfigured judge is disabled after a single warning instead of
   failing all cases. **Circuit breaker**: after `--circuit-breaker`
   consecutive cases with zero judge scores, judge stages are disabled for
   the rest of the run — keyword and latency scoring continue.
5. Results are aggregated per metric (`metrics.aggregate_results`) and
   written to `results/` plus the console summary (`reporter.py`).

## 8. The 503 / rate-limit fix (`evaluation/resilience.py`)

Judge metrics talk to a real provider; provider failures are handled by four
layers instead of the old two linear retries:

1. **Exponential backoff + jitter** — waits `backoff_base * 2^n` seconds
   (capped at `backoff_max`, ±25 % jitter so parallel cases don't retry in
   lockstep). Only *retryable* failures retry: 429, 408/409/425,
   500/502/503/504/529, timeouts, connection errors (by HTTP status code,
   with message-marker fallback). Auth errors and bugs fail immediately.
2. **`Retry-After` honoured** (seconds or HTTP-date, capped at 120 s).
3. **Rate limiting** — `RateLimiter(min_interval=…, max_in_flight=…)` paces
   judge calls across the whole run (see the CLI flags in §4).
4. **Circuit breaker** — see §7 step 4; `--circuit-breaker 0` restores
   always-retry.

## 9. Testing

```bash
# unit tests for every stage module (fully offline, no API keys needed)
pytest tests/evaluation_split -q

# strict typing + lint
pyright                          # strict mode, 0 errors expected
ruff check .

# per-stage smoke through the CLI — retrieval+latency need NO judge/LLM key
python -m deep_evals_matric.cli --stages retrieval,latency --mode retrieval
```

The tests inject fakes (`tests/evaluation_split/helpers.py`: `FakeAgent`,
`FakeMetric`, `StatusError`, `DeadJudge`) and never touch the network. They
import the **real** `project6_1` when available and fall back to
`tests/_stubs/project6_1` in a clean checkout — never install the stub; it
only makes the suite runnable without the app source.

## 10. Extending the harness

### Add a judge-based metric (e.g. a new generator quality score)

1. Add its threshold key to `METRIC_THRESHOLDS` in `config.py`.
2. Append a `(key, factory)` pair in the right stage's factory builder —
   `evaluation/generator.py:build_generator_metric_factories` for answer
   quality, `evaluation/retrieval.py:build_retrieval_metric_factories` for
   retrieval quality.
3. Add a unit test: build the factory list, run the stage with an injected
   `FakeMetric(score=…)` factory, assert scores and pass/fail — same pattern
   as `tests/evaluation_split/test_generator.py`.

### Add a GEval criterion (like correctness / PII leakage)

1. Write the criteria text + `make_xxx_geval(judge)` in `geval.py`.
2. Wire it into the right stage's factory builder (step 2 above).
3. Guardrails that should run only for some cases: add a
   `wants_xxx_check(case)` predicate next to `wants_injection_check` and
   consult it in `SecurityStage.run`.

### Add a whole new stage (e.g. "tools" — did the agent call the right tools?)

```python
# deep_evals_matric/evaluation/tools.py
from dataclasses import dataclass

from ..types import AgentResponse, TestCase
from .base import MetricRunResult


@dataclass
class ToolsStage:
    name: str = "tools"
    uses_judge: bool = False          # True if it calls the judge LLM
    judge_ready: bool = True

    async def run(self, case: TestCase, response: AgentResponse) -> MetricRunResult:
        result = MetricRunResult()
        expected = set(case.expected_evidence_keywords)      # or your own field
        used = set(getattr(response, "tools_used", []))      # your agent's field
        result.scores["tools_used"] = 1.0 if expected <= used else 0.0
        result.pass_fail["tools_used"] = result.scores["tools_used"] == 1.0
        return result

    def preflight(self) -> None: ...
```

Register it in `evaluation/runner.py:build_stages` (add to `STAGE_NAMES` and
the `builders` dict) — then `--stages tools` and `--stages
retrieval,tools` work immediately, as does `Evaluator(...,
stage_names=("tools",))`. Rules the runner relies on:

* attributes `name`, `uses_judge`, `judge_ready`; methods `run(case, response)`
  and `preflight()`
* a judge stage must **self-gate** on `self.judge_ready` — the runner clears
  the flag on misconfiguration or when the circuit breaker trips
* deterministic scoring must never depend on the judge being ready
* add a threshold key in `config.py` and tests mirroring `test_latency.py`

### Add a judge provider (e.g. Groq, Together, self-hosted vLLM)

Add an entry to `JudgeProvider`, `_DEFAULT_MODELS`, `_DEFAULT_BASE_URLS`,
`_API_KEY_ENVS`, `_BASE_URL_ENVS` and `_MODEL_ENVS` in `config.py`.
`judge.py` needs no change (any OpenAI-compatible endpoint works through
`OpenAIModel`), and the CLI choice list follows automatically.

### Evaluate a different agent (reranker, caching, tool-using…)

Anything with `async ask(question, *, skip_generation=False) ->
AgentResponse` and `describe() -> dict` satisfies `RagAgentProtocol`. Pass
it to `Evaluator(...)` or `run_evaluation(...)` directly; `bootstrap.py` is
only the default (real-pipeline) wiring.

### Custom metric factories at runtime

Every judge stage accepts `metric_factories=[(key, factory), …]` — inject
fakes (as the tests do) or your own DeepEval metrics without touching stage
logic. Mix stages freely: `Evaluator(agent, judge, stages=[ToolsStage(),
LatencyStage()])`.

## 11. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `Cannot import 'project6_1...'` | run from the repo root with the project venv active (`bootstrap` adds `src/` itself) |
| `LLM_PROVIDER=fake would evaluate scripted answers` | set a real provider in `.env` — by design |
| `OpenAI API key is not configured` | judge key missing → set `DEEPEVAL_JUDGE_API_KEY` or a provider key, or run `--stages retrieval,latency` |
| many `429`/`503` in results `errors` | lower `--concurrency`, raise `--judge-min-interval`; they are already retried with backoff |
| `Judge metrics disabled for the rest of this run` | circuit breaker tripped — provider was down; fix endpoint/key or set `--circuit-breaker 0` to keep retrying |
| judge metrics `Unscored`, pass rate fine | correct behaviour: failed judge calls never count as failures |
| old scripts broke after the split | they shouldn't — facades keep every old import; see `tests/evaluation_split/test_compat.py` for the guaranteed names |
