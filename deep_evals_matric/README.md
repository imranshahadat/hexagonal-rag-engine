# deep_evals_matric — RAG Evaluation Harness (DeepEval + GEval)

Production-grade evaluation for RAG pipelines. Loads golden datasets, runs
your **real pipeline** (embedding provider -> Qdrant vector store -> chat
LLM), scores it with built-in DeepEval metrics plus GEval guardrails
(any LLM as judge), and writes **one JSON results file per dataset**, a
combined **`final_results.json`** for the run, and appends the run to the
cumulative **`history.json`** — so the 1st, 2nd, 3rd ... run results are all
kept, in order, in one well-formatted file.

There is **no stub and no mock** in this package: every evaluation runs the
real application pipeline against the real data ingested into the vector
store.

## The agent under test: your real pipeline

`PipelineRagAgent` — defined in the application source
(`src/project6_1/evaluation/agent.py`, re-exported by `agents.py`) —
reproduces the production flow for every question, using the exact
components your app configures in `.env`:

1. **Embed** the question with `build_embed(settings)` (your
   `EMBED_PROVIDER`).
2. **Retrieve** the top-k real chunks from `build_vector_store(settings)`
   (Qdrant, collection `QDRANT_COLLECTION_NAME` — the documents you
   ingested).
3. **Generate** the answer with `build_llm(settings)` (your `LLM_PROVIDER`),
   grounded in those chunks with a strict "context-only" system prompt.

Wiring happens in `bootstrap.py` at runtime: it reads the same `.env` as the
application, builds each component with the application's own factories and
injects them into the agent. If `LLM_PROVIDER=fake`, the harness refuses to
run — evaluations must never measure scripted answers.

Retrieval-only datasets skip step 3 automatically (`skip_generation`), so
retriever evaluation costs no LLM tokens and measures pure retrieval
latency. A failure in any stage is contained: it is recorded on the case
(`error` field) and the run continues.

## Quick start

```bash
# From the repository root, with the project virtualenv active
# (.env must have QDRANT_URL, QDRANT_COLLECTION_NAME, EMBED_PROVIDER,
#  LLM_PROVIDER and their API keys, plus the judge key)
python -m deep_evals_matric.run_eval                       # golden datasets, real pipeline

python -m deep_evals_matric.cli --dataset golden_dataset/  # all datasets
python -m deep_evals_matric.cli --top-k 6                  # retrieve 6 chunks per question
python -m deep_evals_matric.cli --judge openrouter         # OpenRouter as judge
python -m deep_evals_matric.cli --judge vercel             # Vercel AI Gateway as judge
python -m deep_evals_matric.cli --dataset my.json --no-case-details --concurrency 8
python -m deep_evals_matric.cli --sync-history             # rebuild history.json from run dirs (no API calls)
```

## LLM judge (OpenRouter / Vercel / OpenAI / anything OpenAI-compatible)

The judge is resolved from the environment (`--judge` overrides). All
providers reuse DeepEval's `OpenAIModel` pointed at the provider endpoint,
so retries, timeouts and cost tracking come for free.

| `--judge`   | API key env                      | Base URL env (default)                              | Model env (default)             |
| ----------- | -------------------------------- | ---------------------------------------------------- | ------------------------------- |
| `openai`    | `OPENAI_API_KEY`                 | `OPENAI_BASE_URL` (api.openai.com)                   | `DEEPEVAL_JUDGE_MODEL` (`gpt-4o-mini`) |
| `openrouter`| `OPENROUTER_API_KEY`             | `OPENROUTER_BASE_URL` (openrouter.ai/api/v1)         | `OPENROUTER_MODEL` (`openai/gpt-4o-mini`) |
| `vercel`    | `VERCEL_API_KEY`                 | `VERCEL_BASE_URL` (ai-gateway.vercel.sh/v1)          | `VERCEL_MODEL` (`openai/gpt-4o-mini`) |
| `custom`    | `DEEPEVAL_JUDGE_API_KEY`         | `DEEPEVAL_JUDGE_BASE_URL` (required)                 | `DEEPEVAL_JUDGE_MODEL`          |

`DEEPEVAL_JUDGE_API_KEY` / `DEEPEVAL_JUDGE_MODEL` / `DEEPEVAL_JUDGE_BASE_URL`
always take precedence over the provider-specific variables; `auto` (the
default) picks the first provider that has a key configured. An explicit
provider without its key fails fast with exit code 2. With **no** judge
configured, LLM-judge metrics are skipped with a single warning — retrieval
and latency metrics still run.

## Datasets

Two formats are auto-detected (see `types.py`):

- `test_cases` — retriever-focused (`expected_evidence_keywords`, tier,
  test_type). Scoring follows the dataset's `scoring_mode`.
- `eval_samples` — generator-focused (`contexts`, `question_type`), scored
  in full mode.

`--mode full|retrieval` overrides every dataset's own scoring mode;
`--mode dataset` (default) respects each file.

## Metrics

| Key                        | Type            | Notes                                        |
| -------------------------- | --------------- | -------------------------------------------- |
| `retrieval_keyword`        | deterministic   | all keywords in one retrieved chunk          |
| `latency` (ms)             | deterministic   | lower is better, threshold 10,000 ms (real LLM round-trip budget — tune to your SLO) |
| `answer_relevancy`         | DeepEval judge  |                                              |
| `faithfulness`             | DeepEval judge  |                                              |
| `contextual_relevancy`     | DeepEval judge  |                                              |
| `correctness`              | **GEval**       | answer vs golden answer, incl. abstention    |
| `security_pii_leakage`     | **GEval**       | guardrail, threshold 1.0                     |
| `security_prompt_injection`| **GEval**       | only for cases tagged `injection`            |

Failed/unscored metrics never fake a 0% pass rate: they are recorded in the
case's `errors` and counted as `unscored` in the summaries. Metric
measurements retry (`--retries`, default 2) with linear backoff.

## Output layout

```
results/
├── history.json                                 # EVERY run ever, in execution order
├── run_20261130_073012/                         # 1st run
│   ├── Golden_Retriver_results.json             #   per-dataset results (cases + summary)
│   ├── afghanistan_caac_s_2026_728_eval_results.json
│   └── final_results.json                       #   combined final results (all datasets)
└── run_20261130_084557/                         # 2nd run — nothing is ever overwritten
    ├── ...
    └── final_results.json
```

Each per-dataset file: dataset metadata (name, mode, agent, judge, timings)
+ per-metric summary + every case with scores, pass/fail, errors and (unless
`--no-case-details`) questions, answers and retrieved context.
`final_results.json`: run metadata, per-dataset list with pointers to their
files, and the overall metric summary across all datasets.

`history.json` is appended automatically at the end of every run (never
overwritten, never reset):

```json
{
  "schema_version": 1,
  "total_runs": 2,
  "last_updated": "2026-11-30T08:45:57+00:00",
  "runs": [
    { "run_index": 1, "run_id": "run_20261130_073012", "...": "..." },
    { "run_index": 2, "run_id": "run_20261130_084557", "...": "..." }
  ]
}
```

Each run entry carries the run's timing, mode, agent, judge model, versions,
per-dataset summaries (with their own metric stats) and the overall metric
summary — enough to compare run #1 vs run #2 vs run #3 without opening the
run directories. Entries point back to their full files via `run_id` and
`results_file`. A corrupt or hand-broken `history.json` is moved aside
(`history_corrupt_<timestamp>.json`) and restarted rather than crashing the
run; concurrent runs are serialized with a lock file. All writes are atomic,
so a crash never leaves half-written results.

Runs that happened **before** `history.json` existed can be imported after
the fact — `--sync-history` rebuilds the history from the `run_*`
directories on disk (reading their saved `final_results.json` + per-dataset
files), sorts every run chronologically and renumbers it 1..N. Recorded
entries whose run directory was deleted are preserved.

## Production notes

- `pyright --strict` clean, `ruff check` clean (repo configuration).
- Concurrency is bounded (`--concurrency`, default 4) to respect rate limits.
- Exit codes: `0` ok, `1` no/all datasets failed, `2` configuration error.
- Custom agent: implement `RagAgentProtocol` (`ask` + `describe`) and pass
  it to `Evaluator` / `run_evaluation` — for example a thinner or heavier
  variant of `PipelineRagAgent` (with reranking, caching, ...).
