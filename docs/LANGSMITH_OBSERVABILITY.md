# LangSmith Observability & Monitoring Guide

Full project-level tracing, token/cost accounting, PII/secret redaction, prompt versioning, feedback capture, and production alerting for `project6_1` (`llm_fabric_errors`).

---

## 1. Configuration

Set these variables in `.env` (see [example.env](../example.env)):

```bash
APP_ENV="dev"                              # dev | staging | prod
APP_VERSION="0.1.0"

# Either LANGSMITH_* or legacy LANGCHAIN_* names are accepted
LANGSMITH_TRACING=true
LANGSMITH_API_KEY="lsv2_pt_..."
LANGSMITH_ENDPOINT="https://api.smith.langchain.com"
LANGSMITH_PROJECT="project6-1-rag"
LANGSMITH_WORKSPACE_ID=""                  # optional for multi-workspace orgs
LANGSMITH_SAMPLING_RATE=1.0                # 0.0..1.0 (lower in high-traffic prod)
LANGSMITH_REDACT_PII=true                  # scrubs secrets + emails/SSNs/phones/cards
LANGSMITH_HIDE_INPUTS=false                # set true for strict zero-input retention
LANGSMITH_HIDE_OUTPUTS=false               # set true for strict zero-output retention
LANGSMITH_PROMPT_REPO=""                   # optional Prompt Hub ID (e.g. org/rag-qa:latest)
LANGSMITH_DEFAULT_TAGS="team:ai"           # comma-separated tags attached to all runs
```

Tracing defaults to **off** (`LANGSMITH_TRACING=false`), so local development and unit tests emit zero network traffic.

---

## 2. Coverage of All 20 LangSmith Observability Data Points

| # | Data Point | Where Captured | Implementation Detail |
| :- | :--- | :--- | :--- |
| 1 | **Model Inputs (Prompts)** | `llm/base.py`, `llm/fake_chat.py`, `mcp_github/agent.py` | Exact `messages` list (system, history, user) logged as sanitized `inputs` on every `llm` run |
| 2 | **Model Outputs (Completions)** | `llm/base.py`, `mcp_github/agent.py` | Raw text completion plus structured Gemini `function_calls` tool-calling decisions |
| 3 | **Run Hierarchy & Parent-Child Links** | `core/observability/langsmith.py` (`trace_span`) | Dual sync/async `langsmith.run_helpers.trace` spans automatically nest across `async` and `asyncio.to_thread()` |
| 4 | **Run Type & Name** | All instrumented adapters & scripts | Categorized as `chain`, `llm`, `retriever`, `embedding`, and `tool` with dotted names (e.g. `rag.chat_turn`, `retriever.qdrant`, `tool.mcp.<name>`) |
| 5 | **Tool Invocations & Arguments** | `mcp_github/agent.py`, `qdrant_store.py`, `redis_cache.py`, `ingestion/service.py` | `tool.mcp.<name>` logs exact arguments, security guard verdicts (duplicate/rug-pull/args-gate), and redacted outputs |
| 6 | **Retrieved Documents (RAG)** | `qdrant_store.py`, `reranker/base.py` | `span.record_documents(...)` emits LangSmith's native `{"documents": [{"page_content", "metadata"}]}` schema |
| 7 | **Agent State & Memory Transitions** | `mcp_github/agent.py`, `scripts/chat.py`, `evaluation/agent.py`, `ingestion/service.py` | `span.record_state_transition(stage, before=..., after=...)` records structured `state_transition:<stage>` run events |
| 8 | **Multi-Turn Thread IDs (`thread_id`)** | `core/observability/langsmith.py` (`trace_scope`), `scripts/chat.py`, `scripts/github_chat.py` | Persistent `thread_id` in `metadata["thread_id"]` stitches turns in LangSmith **Threads** view; `/reset` starts a new thread |
| 9 | **End-to-End & Step Latency** | `SpanHandle.elapsed_ms` + `RunTree` start/end timestamps | Native LangSmith duration plus `latency_ms` metadata and `latency_breakdown` in `PipelineRagAgent` |
| 10 | **Time to First Token (`first_token_time`)** | `BaseLangChainLLM.astream()` + `SpanHandle.record_first_token()` | Emits LangSmith `new_token` event on the first streamed chunk + `first_token_time_ms` metadata |
| 11 | **Input (Prompt) Tokens** | `core/observability/pricing.py` | Captures `input_tokens` + `input_token_details` (`cache_read`, `cache_creation`) from LangChain & `google-genai` |
| 12 | **Output (Completion) Tokens** | `core/observability/pricing.py` | Captures `output_tokens` + `output_token_details` (`reasoning` / Gemini `thoughts_token_count`) |
| 13 | **Total Token Usage** | `TokenUsage.to_langsmith_usage_metadata()` | Attached via `RunTree.set(usage_metadata=...)` so LangSmith aggregates per-step and per-trace totals |
| 14 | **Estimated Cost (USD)** | `core/observability/pricing.py` (`MODEL_PRICING_USD`) | Computes `input_cost`, `output_cost`, `total_cost` (including cached-input discount) even across OpenRouter/Vercel gateway prefixes |
| 15 | **Model Name & Provider** | `llm/base.py`, `embed/base.py`, `reranker/base.py`, `mcp_github/agent.py` | Sets `ls_model_name` and `ls_provider` on every model span |
| 16 | **Model Hyperparameters** | `BaseLangChainLLM._hyperparameters()`, `mcp_github/agent.py` | Records `ls_temperature`, `ls_max_tokens`, `llm_timeout`, `llm_max_retries` |
| 17 | **Prompt Template Versions** | `resolve_prompt_template()` + `SpanHandle.record_prompt_version()` | Pulls from LangSmith Prompt Hub when `LANGSMITH_PROMPT_REPO` is set, or stamps local prompts with a deterministic SHA-256 `prompt_commit` |
| 18 | **Environments & Custom Tags** | `TraceContext.build_tags()` | Auto-tags `env:<app_env>`, `LANGSMITH_DEFAULT_TAGS`, provider/model/stage tags, plus per-request custom tags |
| 19 | **Custom Key-Value Metadata** | `trace_scope(...)` | Propagates `user_id`, `session_id`, `thread_id`, `app_version`, `experiment_group`, and arbitrary caller metadata (also correlated into `structlog`) |
| 20 | **Exceptions, Tracebacks & Feedback Scores** | `_TraceSpan._finalize()`, `record_feedback()`, `record_batch_eval_feedback()`, `scripts/{chat,github_chat}.py`, `deep_evals_matric/evaluation/runner.py` | Captures `error_type`, `error_message`, full formatted `traceback`; interactive `/feedback up|down` and automated DeepEval/GEval scores attach directly to `run_id` |

---

## 3. Using the Observability Helpers in Application Code

### Propagate Dynamic Tags, Metadata & Multi-Turn Threads

```python
from project6_1.core.observability import record_feedback, trace_scope, trace_span

with trace_scope(
    thread_id="conv-1234",
    session_id="sess-99",
    user_id="user-42",
    experiment_group="hybrid-rrf-v2",
    tags=("feature:hybrid-search", "tier:enterprise"),
    metadata={"tenant": "acme"},
):
    async with trace_span("api.rag_answer", run_type="chain", inputs={"question": q}) as span:
        answer = await pipeline.ask(q)
        span.set_outputs({"answer": answer})
        run_id = span.run_id

# Later, when the user clicks thumbs up/down:
if run_id:
    record_feedback(run_id, "user_feedback", score=1.0, value="up", comment="Accurate citation")
```

### Secret & PII Redaction

- Secrets matching `core/security/guard.py::SECRET_PATTERNS` (OpenAI, OpenRouter, AWS, Bearer, GitHub PATs, Google API keys, LangSmith `lsv2_`/`ls__` keys) are **always** scrubbed.
- When `LANGSMITH_REDACT_PII=true` (the default), email addresses, US SSNs, North American phone numbers, and Luhn-valid payment card numbers are replaced with `[REDACTED_*]` placeholders both inside `trace_span` and via LangSmith's `Client(anonymizer=...)`.
- Safe telemetry keys (`input_tokens`, `output_tokens`, `max_tokens`, `first_token_time`) are explicitly exempt from key-based masking.

---

## 4. Monitoring Cost Spikes, Latency, Error Rates & Alerting in LangSmith

### Recommended LangSmith Monitoring Dashboards
In LangSmith → **Tracing Projects** → `project6-1-rag` → **Monitor**:
1. **Cost & Token Usage:** Plot `Total Cost (USD)` and `Total Tokens` grouped by `metadata.environment` and `metadata.ls_model_name` (watch `llm.*` and `agent.github_mcp` runs).
2. **Latency & TTFT:** Track P50 / P95 / P99 latency on `rag.chat_turn`, `retriever.qdrant`, and `llm.*` runs, plus `first_token_time` on streaming runs.
3. **Error & Guard Rates:** Filter `Status = Error` grouped by `metadata.error_type` (e.g. `LLMRateLimitError`, `VectorStoreError`, `IndexingError`) and track `eval:*` + `user_feedback` averages over time.

### Recommended LangSmith Alerts & Automation Rules
In LangSmith → **Project Settings** → **Alerts** (and **Rules**):

| Signal | Metric / Filter | Suggested Threshold | Action |
| :--- | :--- | :--- | :--- |
| **Error Rate Spike** | `% Error Runs` on `env:prod` | `> 5%` over 5 minutes | Slack / PagerDuty webhook |
| **P95 Latency Regression** | `P95 Latency` on `name = rag.chat_turn` | `> 8.0s` over 10 minutes | Slack alert to `#ai-ops` |
| **Cost Spike / Runaway Loop** | `Total Cost` per hour OR single trace `total_cost > $0.10` | `> 2x` daily baseline | Webhook + inspect `agent.github_mcp` iterations |
| **Quality Drop (Feedback)** | `user_feedback` avg `< 0.7` OR `eval:faithfulness < 0.75` | 1-hour rolling window | Auto-add failing traces to an annotation queue / golden dataset |
| **Security Guard Triggers** | `state_transition:guard_sanitized` or `blocked = true` spike | `> 10` events / 15 min | Security webhook alert |

To test alerts safely without polluting production metrics, filter alert rules on tag `env:prod` and verify in `env:staging` first.

---

## 5. Verification Checklist

1. **Offline self-check (no API key needed):**
   ```bash
   uv run python scripts/verify_langsmith.py --offline
   ```
   Confirm all 9 checks print `[PASS]`.
2. **Startup health check:**
   ```bash
   uv run python -m project6_1
   ```
   Verify `langsmith: ok (project=project6-1-rag)` when enabled (or `disabled` when off).
3. **Live test trace:**
   ```bash
   LANGSMITH_TRACING=true LANGSMITH_API_KEY="lsv2_pt_..." uv run python scripts/verify_langsmith.py --live
   ```
   Open LangSmith → **Tracing Projects** → `project6-1-rag` and confirm:
   - Root `verify.rag_agent_turn` trace appears with 5 nested children (`retriever.qdrant`, `tool.mcp.get_repo`, `llm.openai.generate`, `llm.openai.stream`, `verify.simulated_error`).
   - `Threads` tab shows the printed `thread_id`.
   - `llm.openai.generate` displays `ls_model_name`, `ls_provider`, token counts (with cached & reasoning breakdowns), and USD cost.
   - `llm.openai.stream` displays `first_token_time` (`new_token` event).
   - `verify.simulated_error` displays the full Python traceback.
   - `Feedback` tab on the root run shows `user_feedback = 1.0`, `eval:faithfulness = 0.95`, and `eval:answer_relevancy = 0.92`.
   - Email address in the root input is redacted as `[REDACTED_EMAIL]`.
