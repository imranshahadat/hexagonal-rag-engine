# `src/project6_1/domains/infrastructure/reranker/` — Document Reranker Adapters

## Purpose
Implements the `BaseReranker` port for second-stage passage re-scoring after vector retrieval, providing a shared retry/logging base class (`BaseLangChainReranker`), registry factory (`build_reranker`), and the Cohere adapter (`CohereReranker`).

## File-by-File Breakdown

| File | Key Symbols | Inputs / Outputs | Role |
| :--- | :--- | :--- | :--- |
| `__init__.py` | Empty package marker | — | Marks `reranker` as a Python package. |
| `base.py` | `BaseLangChainReranker(BaseReranker)` (`PROVIDER`, `DEFAULT_RERANK_MODEL`, `rerank()`, abstract `_get_configured_model_name()`, `_get_provider_api_key()`, `_rerank_sync()`) | `RerankRequest` + optional `top_k` → `list[RerankResult]`. | Defaults `top_k` to `settings.rerank_top_k`, offloads `_rerank_sync` to a thread, maps raw exceptions via `LLMError.from_provider_error()`, retries via `with_retry(..., max_attempts=llm_max_retries)`, and logs `rerank_call` latency. |
| `builder.py` | `_resolve_attr()`, `build_provider()` | Registry, provider, API key path, error class, `AppSettings` → adapter instance. | Validates provider registration and API key presence (`APIKeyMissingError`). |
| `factory.py` | `RERANKER_REGISTRY = {"cohere": CohereReranker}`, `API_KEY_REQUIREMENTS = {"cohere": "cohere_api_key"}`, `build_reranker(settings=None) -> BaseReranker`, `available_rerankers()` | Reads `settings.rerank_provider`; raises `LLMProviderError` for unregistered providers. | Factory building the configured reranker adapter. |
| `cohere_rerank.py` | `CohereReranker(BaseLangChainReranker)` (`PROVIDER = "cohere"`, `DEFAULT_RERANK_MODEL = "rerank-v5.0-fast"`) | Uses `langchain_cohere.CohereRerank(model=..., cohere_api_key=..., top_n=20)`. | Converts texts to LangChain `Document`s, calls `compress_documents()`, slices `[:top_k]`, and returns `{document, score, index}` dicts (where `index` is the new 0-based rank). |

## Connections & Data Flow
- **Upstream callers:** `scripts/chat.py` (optional rerank step), `scripts/verify_all.py`, `scripts/verify_reranker.py`, `tests/unit/test_reranker.py`.
- **Downstream calls:** `core/config/settings.py`, `core/exceptions/{base,llm}.py`, `core/logging/setup.py`, `core/resilience/retry.py`, `domains/interfaces/reranker/base.py`, `langchain-cohere`, `langchain-core`.

## How to Run
```bash
# Run offline reranker unit tests
uv run pytest tests/unit/test_reranker.py -v

# Live smoke test against Cohere Rerank API (requires COHERE_API_KEY in .env)
uv run python scripts/verify_reranker.py
```
