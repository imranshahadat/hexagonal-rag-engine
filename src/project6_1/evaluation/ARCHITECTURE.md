# `src/project6_1/evaluation/` — Production RAG Evaluation Agent

## Purpose
Houses the real production RAG agent (`PipelineRagAgent`) and its wiring factory (`build_pipeline_agent`) inside the application package so both the DeepEval CLI harness (`deep_evals_matric/`) and the pytest DeepEval suite (`tests/deepeval/`) measure the exact production pipeline (`embed -> Qdrant -> LLM`) rather than mocks or synthetic outputs.

## File-by-File Breakdown

| File | Key Symbols | Inputs / Outputs | Role |
| :--- | :--- | :--- | :--- |
| `__init__.py` | Re-exports `DEFAULT_SYSTEM_PROMPT`, `AgentResponse`, `ChunkMetadata`, `PipelineRagAgent`, `build_pipeline_agent` | Package facade | Public export surface imported by `deep_evals_matric/agents.py` and `deep_evals_matric/types.py`. |
| `agent.py` | `DEFAULT_SYSTEM_PROMPT`, `ChunkMetadata`, `AgentResponse`, `PipelineRagAgent` (`ask(question, *, skip_generation=False)`, `describe()`, `_build_messages()`), `_chunk_metadata()` | `BaseEmbed`, `BaseVectorStore`, `BaseLLM` → `AgentResponse` containing `actual_answer`, `context`, `context_metadata`, `latency_ms`, `latency_breakdown` (`embedding_ms`, `retrieval_ms`, `generation_ms`), and `error`. | Executes real embed → Qdrant search → grounded LLM answer with per-stage timing. Contains exceptions inside `AgentResponse.error` so one failing question never aborts a multi-case evaluation run. Supports `skip_generation=True` for retrieval-only runs. |
| `bootstrap.py` | `build_pipeline_agent(settings=None, *, top_k=4, system_prompt=DEFAULT_SYSTEM_PROMPT) -> PipelineRagAgent` | `AppSettings` (or `get_settings()`) → wired `PipelineRagAgent`. | Rejects `LLM_PROVIDER=fake` with `ConfigError`; lazily imports and calls `build_embed`, `build_vector_store`, and `build_llm`. |

> **Security Note:** Unlike `scripts/chat.py`, `PipelineRagAgent._build_messages()` does not currently call `core/security/guard.py::sanitize_chunks()` or wrap chunks in `<untrusted_context>` / call `redact_secrets()` on the final answer (even though `core/security/guard.py`'s docstring mentions the eval agent).

## Connections & Data Flow
- **Upstream callers:** `deep_evals_matric/agents.py`, `deep_evals_matric/types.py`, `deep_evals_matric/bootstrap.py`, `tests/deepeval/conftest.py` (currently commented out).
- **Downstream calls:** `core/config/settings.py`, `core/exceptions/base.py` (`ConfigError`), `domains/interfaces/{embed,llm,vector_store}/base.py`, lazy `domains/infrastructure/{embed,llm,vector_store}/factory.py`.

## How to Run
```bash
# Run the full evaluation harness driving PipelineRagAgent (requires real .env providers + Qdrant)
uv run python -m deep_evals_matric.run_eval

# Run retrieval + latency only (no judge LLM required; still calls real embed + Qdrant)
uv run python -m deep_evals_matric.cli --stages retrieval,latency --mode retrieval
```
