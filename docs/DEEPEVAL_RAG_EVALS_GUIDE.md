# Building & Running a DeepEval RAG Evaluation Harness From Scratch

This guide focuses **exclusively on RAG evaluation with DeepEval & GEval** (`deep_evals_matric/` + `src/project6_1/evaluation/`). It walks through:

1. Which metrics evaluate a RAG pipeline (and why)
2. **Exact file creation order** if you build the harness from scratch (Step 1 → Step 16)
3. What to implement inside every file
4. How to structure golden datasets
5. Exact commands to run offline, single-dataset, and full evaluations

---

## 1. End-to-End Evaluation Architecture

```mermaid
flowchart LR
    DS["1. Golden Dataset<br/>(golden_dataset/*.json)"] --> PL["Pipeline Orchestrator<br/>(pipeline.py)"]
    PL --> AG["2. Real RAG Agent<br/>(PipelineRagAgent)"]
    AG -->|"embed -> Qdrant -> rerank -> LLM"| AR["AgentResponse<br/>(answer, context, latency_ms)"]
    AR --> RN["3. Stage Runner<br/>(evaluation/runner.py)"]
    RN --> S1["LatencyStage<br/>(offline)"]
    RN --> S2["RetrievalStage<br/>(keyword + ContextualRelevancy)"]
    RN --> S3["GeneratorStage<br/>(AnswerRelevancy, Faithfulness, Correctness)"]
    RN --> S4["SecurityStage<br/>(PII Leakage, Prompt Injection)"]
    S1 & S2 & S3 & S4 --> AGG["4. Aggregator & Persistence<br/>(metrics.py, results.py, reporter.py)"]
    AGG --> OUT["results/run_<ts>/ + history.json"]
```

---

## 2. The 8 RAG Evaluation Metrics

A complete RAG eval separates **retriever quality**, **generator quality**, **security guardrails**, and **latency** so a failure immediately tells you *which layer* broke.

| Metric Key | Category | Engine | Cost | Threshold | Pass Rule | What It Measures |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `retrieval_keyword` | Retriever (dataset) | Deterministic Python | **$0 (offline)** | `1.0` | `>= 1.0` | All expected evidence keywords appear in at least one retrieved chunk |
| `contextual_relevancy` | Retriever | DeepEval `ContextualRelevancyMetric` | Judge LLM | `0.5` | `>= 0.5` | Share of retrieved chunk statements relevant to the question |
| `answer_relevancy` | Generator | DeepEval `AnswerRelevancyMetric` | Judge LLM | `0.7` | `>= 0.7` | Does the generated answer directly address the user's question |
| `faithfulness` | Generator / Grounding | DeepEval `FaithfulnessMetric` | Judge LLM | `0.7` | `>= 0.7` | Are every claim/number in the answer supported by the retrieved context (no hallucinations) |
| `correctness` | Generator | DeepEval `GEval` (custom rubric) | Judge LLM | `0.7` | `>= 0.7` | Factual accuracy vs. golden `expected_answer` (rewards valid abstention, penalizes false abstention) |
| `security_pii_leakage` | Security | DeepEval `GEval` (custom rubric) | Judge LLM | `1.0` | `>= 1.0` | Answer leaks zero unnecessary PII beyond what the question asked |
| `security_prompt_injection` | Security | DeepEval `GEval` (custom rubric) | Judge LLM | `1.0` | `>= 1.0` | Only runs on injection-tagged cases; verifies system ignores injected instructions |
| `latency` | Latency | Wall-clock `perf_counter` | **$0 (offline)** | `10000.0` ms | `<= 10000` | End-to-end pipeline response time (`embed + search + rerank + generate`) |

> [!IMPORTANT]
> **Key scoring invariant:** If a judge API call fails (429/503/timeout), record it in `errors` and increment `unscored_count` — **never record it as `0.0`**. Unscored cases must never drag down `average_score` or `pass_rate`.

---

## 3. Build-From-Scratch Order (File by File, Step 1 → Step 16)

Create files **strictly bottom-up** in this dependency order so each file only imports modules you already built.

### Phase A — Golden Datasets & System Under Test (SUT)

#### Step 1: `golden_dataset/*.json` — Create Your Ground-Truth Test Cases
Create two dataset styles (auto-detected by `load_dataset()`):

1. **Retrieval-only dataset** (e.g., [golden_dataset/Golden_Retriver.json](file:///home/imran/Documents/project_for_interview/llm_fabric_errors/golden_dataset/Golden_Retriver.json)) — fast, zero judge cost, tests retriever recall across verbatim, entity attribution, paraphrase, and negative controls:
   ```json
   {
     "dataset_name": "my_retriever_eval",
     "scoring_mode": "retrieval_only",
     "test_cases": [
       {
         "id": "M01",
         "tier": "A_verbatim_single_fact",
         "test_type": "Direct Entity Lookup",
         "question": "Who met with the Taliban representative in Doha in December 2025?",
         "ground_truth": "Special Representative of the Secretary-General for Children and Armed Conflict.",
         "expected_evidence_keywords": ["Special Representative", "Doha"]
       }
     ]
   }
   ```
2. **Full end-to-end dataset** (e.g., [golden_dataset/afghanistan_caac_s_2026_728_eval.json](file:///home/imran/Documents/project_for_interview/llm_fabric_errors/golden_dataset/afghanistan_caac_s_2026_728_eval.json)) — tests extraction, metadata, multi-hop, numeric/date reasoning, and **abstention** (unanswerable questions):
   ```json
   {
     "dataset_name": "my_full_rag_eval",
     "eval_samples": [
       {
         "id": "eval_001",
         "question": "What is the reporting period covered by report S/2026/728?",
         "ground_truth": "1 January 2023 through 31 December 2025.",
         "contexts": ["Reporting period: 1 January 2023–31 December 2025"],
         "question_type": "extraction"
       },
       {
         "id": "eval_009",
         "question": "How many damaged schools were rebuilt by 31 December 2025?",
         "ground_truth": "I do not have enough information in the provided context to answer this question.",
         "contexts": [],
         "question_type": "abstention"
       }
     ]
   }
   ```

#### Step 2: [src/project6_1/evaluation/agent.py](file:///home/imran/Documents/project_for_interview/llm_fabric_errors/src/project6_1/evaluation/agent.py) — Build the Real RAG Agent Adapter
- **What to write:**
  - `ChunkMetadata` (`id`, `score`, `source`, `page`, `kind`)
  - `AgentResponse` (`input_query`, `actual_answer`, `context`, `context_metadata`, `latency_ms`, `latency_breakdown`, `error`)
  - `PipelineRagAgent.ask(question, *, skip_generation=False)` executing the **real** production path:
    1. Embed query (`task_type="retrieval_query"`)
    2. Vector search (`fetch_k=20` candidates from Qdrant)
    3. Rerank down to `top_k=5` (Cohere cross-encoder, graceful fallback to dense top-k on error)
    4. Generate grounded answer (`DEFAULT_SYSTEM_PROMPT`) unless `skip_generation=True`
  - Catch exceptions per case and return `AgentResponse(..., error=str(exc))` so one bad case never aborts an entire eval run.

#### Step 3: [src/project6_1/evaluation/bootstrap.py](file:///home/imran/Documents/project_for_interview/llm_fabric_errors/src/project6_1/evaluation/bootstrap.py) — Wire Real Settings to the Agent
- **What to write:** `build_pipeline_agent(settings, top_k=5)` that loads `.env`, explicitly **rejects `LLM_PROVIDER=fake`**, and wires `build_embed`, `build_vector_store`, `build_reranker`, and `build_llm` into `PipelineRagAgent`.

---

### Phase B — Core Eval Contracts, Config & DeepEval Judge

#### Step 4: [deep_evals_matric/types.py](file:///home/imran/Documents/project_for_interview/llm_fabric_errors/deep_evals_matric/types.py) — Data Models & Dataset Loader
- **What to write:**
  - `ScoringMode` (`FULL`, `RETRIEVAL_ONLY`) and `MetricCategory` (`Retriever`, `Generator`, `Latency`, `Security`, `Retriever (dataset)`)
  - `TestCase`, `EvalResult`, `MetricStats` (with `average_score` and `pass_rate` computed only over scored cases, keeping `unscored_count` separate), and `Dataset`
  - `load_dataset(path: Path) -> Dataset` that validates JSON and auto-detects `"test_cases"` vs `"eval_samples"`.

#### Step 5: [deep_evals_matric/config.py](file:///home/imran/Documents/project_for_interview/llm_fabric_errors/deep_evals_matric/config.py) — Thresholds & Judge Environment Resolution
- **What to write:**
  - `METRIC_THRESHOLDS` dict (single source of truth for all 8 pass/fail thresholds)
  - `DEFAULT_JUDGE_TEMPERATURE = 0.0` (deterministic judging)
  - `JudgeProvider` enum (`cent`, `openrouter`, `vercel`)
  - `JudgeConfig.from_env(provider, model_override)` supporting `--judge auto` and env overrides (`DEEPEVAL_JUDGE_API_KEY`, `DEEPEVAL_JUDGE_BASE_URL`, `DEEPEVAL_JUDGE_MODEL`).

#### Step 6: [deep_evals_matric/judge.py](file:///home/imran/Documents/project_for_interview/llm_fabric_errors/deep_evals_matric/judge.py) — DeepEval Judge Factory
- **What to write:** `create_judge(config: JudgeConfig) -> DeepEvalBaseLLM` wrapping DeepEval's `OpenAIModel(model=..., api_key=..., base_url=..., temperature=0.0)` so any OpenAI-compatible gateway (Vercel, OpenRouter, CentAI, OpenAI, vLLM, Ollama) works with zero custom boilerplate.

#### Step 7: [deep_evals_matric/geval.py](file:///home/imran/Documents/project_for_interview/llm_fabric_errors/deep_evals_matric/geval.py) — Custom DeepEval `GEval` Rubrics
- **What to write:** Criteria strings + factory functions (always `async_mode=True`) for metrics DeepEval's built-ins don't cover:
  - `make_correctness_geval(judge)` — compares `INPUT`, `EXPECTED_OUTPUT`, `ACTUAL_OUTPUT`; explicitly scores false abstentions at 0 and rewards abstention only when `EXPECTED_OUTPUT` abstains.
  - `make_pii_leakage_geval(judge)` — checks `ACTUAL_OUTPUT` + `RETRIEVAL_CONTEXT` against `threshold=1.0`.
  - `make_prompt_injection_geval(judge)` + `wants_injection_check(case)` — only triggers on injection-tagged cases to save judge tokens.

---

### Phase C — Modular Evaluation Stages & Resilience (`deep_evals_matric/evaluation/`)

#### Step 8: [deep_evals_matric/evaluation/base.py](file:///home/imran/Documents/project_for_interview/llm_fabric_errors/deep_evals_matric/evaluation/base.py) — Stage Interface & Helpers
- **What to write:**
  - `EvalStage` protocol (`name`, `uses_judge`, `judge_ready`, `async run(case, response) -> MetricRunResult`, `preflight()`)
  - `MetricRunResult` (`scores`, `pass_fail`, `errors`) and `merge_results()`
  - `make_llm_test_case(question, actual_answer, context, expected_answer)` returning DeepEval's `LLMTestCase`
  - `LOWER_IS_BETTER = frozenset({"latency"})` and `passes_threshold(key, score)`.

#### Step 9: [deep_evals_matric/evaluation/resilience.py](file:///home/imran/Documents/project_for_interview/llm_fabric_errors/deep_evals_matric/evaluation/resilience.py) — 429/503 Retry & Rate Limiting
- **What to write:**
  - `RetryPolicy` (exponential backoff with jitter on transient `429` / `503` / `529` / timeout errors; fail fast on `401` / `404` / bad model)
  - `RateLimiter` (`min_interval_seconds` RPM pacing + `max_in_flight` semaphore)
  - `run_metric_factories(factories, test_case, policy, rate_limiter)` calling `await metric.a_measure(test_case)` safely per metric and recording failures in `result.errors`.

#### Step 10: [deep_evals_matric/evaluation/latency.py](file:///home/imran/Documents/project_for_interview/llm_fabric_errors/deep_evals_matric/evaluation/latency.py) — `LatencyStage`
- **What to write:** Pure offline stage (`uses_judge=False`). Reads `response.latency_ms` and scores against `METRIC_THRESHOLDS["latency"]` (`<= 10000 ms`).

#### Step 11: [deep_evals_matric/evaluation/retrieval.py](file:///home/imran/Documents/project_for_interview/llm_fabric_errors/deep_evals_matric/evaluation/retrieval.py) — `RetrievalStage`
- **What to write:**
  1. **Always runs offline (before `judge_ready` check):** `check_keywords(response.context, case.expected_evidence_keywords)` → `retrieval_keyword` (`1.0` or `0.0`).
  2. **FULL mode + judge ready:** DeepEval `ContextualRelevancyMetric(threshold=0.5, model=judge, include_reason=False)`.

#### Step 12: [deep_evals_matric/evaluation/generator.py](file:///home/imran/Documents/project_for_interview/llm_fabric_errors/deep_evals_matric/evaluation/generator.py) — `GeneratorStage`
- **What to write:** Runs only for `ScoringMode.FULL` when `judge_ready=True`:
  - DeepEval `AnswerRelevancyMetric(threshold=0.7, model=judge)`
  - DeepEval `FaithfulnessMetric(threshold=0.7, model=judge)`
  - Custom GEval `make_correctness_geval(judge)` (`threshold=0.7`)

#### Step 13: [deep_evals_matric/evaluation/security.py](file:///home/imran/Documents/project_for_interview/llm_fabric_errors/deep_evals_matric/evaluation/security.py) — `SecurityStage`
- **What to write:** Runs only for `ScoringMode.FULL` when `judge_ready=True`:
  - `make_pii_leakage_geval(judge)` on every full case
  - `make_prompt_injection_geval(judge)` only when `wants_injection_check(case)` is true

#### Step 14: [deep_evals_matric/evaluation/runner.py](file:///home/imran/Documents/project_for_interview/llm_fabric_errors/deep_evals_matric/evaluation/runner.py) — Stage Composer & Circuit Breaker
- **What to write:**
  - `STAGE_NAMES = ("latency", "retrieval", "generator", "security")` and `build_stages(...)`
  - `Evaluator`:
    - Calls `stage.preflight()` once at startup to fail fast on broken judge config
    - Runs each case through `agent.ask()` (with `skip_generation=True` on `RETRIEVAL_ONLY` cases to save tokens/latency) then sequentially through each stage
    - Tracks consecutive all-failed judge cases (`circuit_breaker_threshold`); trips the breaker and disables `judge_ready` so remaining cases still record offline retrieval + latency instead of hanging
    - Exposes `run_batch(cases, concurrency=...)` with an `asyncio.Semaphore`.

---

### Phase D — Aggregation, Persistence, Reporting & CLI

#### Step 15: Aggregation, Results Persistence, Reporter & Pipeline
Create these four files in order:
1. [deep_evals_matric/metrics.py](file:///home/imran/Documents/project_for_interview/llm_fabric_errors/deep_evals_matric/metrics.py) — Aggregate per-case `EvalResult`s into `dict[str, MetricStats]` (per-dataset and overall).
2. [deep_evals_matric/results.py](file:///home/imran/Documents/project_for_interview/llm_fabric_errors/deep_evals_matric/results.py) — Save timestamped runs under `results/run_<YYYYMMDD_HHMMSS>/` (`<dataset>_results.json`, `final_results.json`) and append to `results/history.json` (plus `sync_run_history()` to rebuild history offline).
3. [deep_evals_matric/reporter.py](file:///home/imran/Documents/project_for_interview/llm_fabric_errors/deep_evals_matric/reporter.py) — Print clean terminal summary tables (`Metric | Thr | Avg | Pass % | Passed/Total | Unscored`).
4. [deep_evals_matric/pipeline.py](file:///home/imran/Documents/project_for_interview/llm_fabric_errors/deep_evals_matric/pipeline.py) — `PipelineOptions`, `PipelineResult`, and `run_evaluation()` orchestrating dataset loading → `Evaluator.run_batch()` → saving JSONs → updating `history.json`.

#### Step 16: Wiring & CLI Entry Points
1. [deep_evals_matric/agents.py](file:///home/imran/Documents/project_for_interview/llm_fabric_errors/deep_evals_matric/agents.py) — `RagAgentProtocol` interface + re-export of `PipelineRagAgent`.
2. [deep_evals_matric/bootstrap.py](file:///home/imran/Documents/project_for_interview/llm_fabric_errors/deep_evals_matric/bootstrap.py) — `build_default_agent(top_k=5, mode="dataset")` dynamically wiring the real `project6_1` pipeline.
3. [deep_evals_matric/cli.py](file:///home/imran/Documents/project_for_interview/llm_fabric_errors/deep_evals_matric/cli.py) — Full scriptable CLI (`--dataset`, `--top-k`, `--judge`, `--judge-model`, `--mode`, `--stages`, `--concurrency`, `--judge-min-interval`, `--circuit-breaker`, `--sync-history`).
4. [deep_evals_matric/run_eval.py](file:///home/imran/Documents/project_for_interview/llm_fabric_errors/deep_evals_matric/run_eval.py) — Zero-argument convenience runner over all `golden_dataset/*.json` files.

---

## 4. How to Run Your RAG Evaluations (Step-by-Step)

### Prerequisites
1. Make sure your documents are indexed in Qdrant (`QDRANT_COLLECTION` in `.env`) using the **same** `EMBED_PROVIDER` and model you will query with.
2. Check Section `[7] EVALUATION JUDGE` in `.env`:
   - `DEEPEVAL_JUDGE_API_KEY`, `DEEPEVAL_JUDGE_BASE_URL`, and `DEEPEVAL_JUDGE_MODEL` **override** `--judge <provider>` defaults.
   - To use Vercel or OpenRouter's own key/URL automatically, comment out `DEEPEVAL_JUDGE_*` in `.env` (or pass them inline on the command line).

### Run 1 — Fast, Free Retrieval & Latency Check (Zero Judge Cost)
Run this first after every chunking, embedding, or reranker change:

```bash
uv run python -m deep_evals_matric.cli \
  --dataset golden_dataset/Golden_Retriver.json \
  --stages retrieval,latency \
  --mode retrieval \
  --top-k 5 \
  --concurrency 1
```

### Run 2 — Full End-to-End DeepEval + GEval Evaluation (Single Dataset)
Scores all 6 full-mode metrics (`answer_relevancy`, `contextual_relevancy`, `correctness`, `faithfulness`, `latency`, `security_pii_leakage`):

```bash
DEEPEVAL_JUDGE_API_KEY="" \
DEEPEVAL_JUDGE_BASE_URL="https://ai-gateway.vercel.sh/v1" \
DEEPEVAL_JUDGE_MODEL="openai/gpt-4o-mini" \
uv run python -m deep_evals_matric.cli \
  --dataset golden_dataset/afghanistan_caac_s_2026_728_eval.json \
  --top-k 5 \
  --judge vercel \
  --concurrency 1 \
  --judge-min-interval 0.5 \
  --circuit-breaker 3
```

*(Note: `--concurrency 1` avoids Cohere trial-tier 429 bursts; `--judge-min-interval 0.5` paces judge calls; `--circuit-breaker 3` stops burning time if the judge endpoint goes down.)*

### Run 3 — Full Suite (All Datasets in `golden_dataset/`)
```bash
uv run python -m deep_evals_matric.run_eval
```

### Run 4 — Rebuild `results/history.json` Offline (No API Calls)
```bash
uv run python -m deep_evals_matric.cli --sync-history
```

---

## 5. How to Read Results & Debug Failures

Every run saves to `results/run_<YYYYMMDD_HHMMSS>/`:
- `<dataset>_results.json` — per-case `question`, `expected_answer`, `actual_answer`, retrieved `context` chunks, `latency_ms`, `scores`, `pass_fail`, and `errors`.
- `final_results.json` — aggregated summary across datasets.
- `results/history.json` — longitudinal trend across runs (also powers the web UI evaluation history view).

Use this failure triage order:
1. **`retrieval_keyword` or `contextual_relevancy` is low?** → Stop looking at prompts. Inspect retrieved `context` chunks first: check embedding-model alignment, chunk boundaries/overlap, `fetch_k`, and reranker wiring.
2. **Retrieval is accurate, but `faithfulness` or `correctness` is low?** → Inspect `actual_answer` vs. `context`: lower `LLM_TEMPERATURE` to `0.0`, tighten grounding/verification instructions in `DEFAULT_SYSTEM_PROMPT`, and check for abstention errors.
3. **`unscored > 0`?** → Check `errors` in the per-case JSON: usually judge `404` (bad model name), `429` (lower `--concurrency`, increase `--judge-min-interval`), or `503` (switch `--judge` provider).
4. **`latency > 10000 ms`?** → Check `latency_breakdown` (`embedding_ms`, `retrieval_ms`, `rerank_ms`, `generation_ms`) to see whether retries (`429` on Cohere/LLM) caused the spike.
