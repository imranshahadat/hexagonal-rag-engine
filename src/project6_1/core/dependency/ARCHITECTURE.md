# `src/project6_1/core/dependency/` — Dependency Injection & Startup Health Checks

## Purpose
Serves as the application's process-scoped composition root. Wires cached singleton adapters (chat LLM, semantic cache, query summarizer) from `AppSettings` and provides `run_startup_health_checks()` to probe all configured external services without raising on failure.

## File-by-File Breakdown

### `providers.py`
| Symbol | Signature / Type | Inputs / Outputs | Role |
| :--- | :--- | :--- | :--- |
| `DEFAULT_BASE_URLS` | `dict[LLMProviderEnum, str]` | Maps each enum member to its default base URL (`""` for `FAKE` and `GEMINI`). | Reference table mirroring `AppSettings` URL defaults. |
| `DEFAULT_MODELS` | `dict[LLMProviderEnum, str]` | Maps each enum member to its default chat model (`fake`, `gpt-4o-mini`, `openai/gpt-4o-mini`, `gemini-1.5-flash`, `command-r-plus`). | Reference table mirroring `AppSettings` model defaults. |
| `get_llm()` | `@lru_cache(maxsize=1) -> BaseLLM` | Reads `get_settings()`; returns cached `BaseLLM`. | Calls `build_llm(settings)` and logs `"llm_wired"` when `settings.llm_announce` is `True`. |
| `reset_llm_cache()` | `() -> None` | None | Clears `get_llm`, calls `reset_summarizer_cache()`, and calls `reset_settings_cache()`. |
| `get_semantic_cache()` | `@lru_cache(maxsize=1) -> BaseSemanticCache \| None` | Reads `get_settings()`; returns cached cache adapter or `None`. | Calls `build_semantic_cache(get_settings())`; logs `"semantic_cache_disabled"` when disabled. |
| `get_query_summarizer()` | `@lru_cache(maxsize=1) -> BaseQuerySummarizer` | Reads `get_settings()`; returns cached `LLMQuerySummarizer`. | Wires `LLMQuerySummarizer(settings, build_llm(settings))`. |
| `reset_summarizer_cache()` | `() -> None` | None | Clears both `get_query_summarizer` and `get_semantic_cache` LRU caches. |
| `run_startup_health_checks()` | `async (settings: AppSettings \| None = None) -> dict[str, str]` | Optional `AppSettings`; returns `{"llm", "embed", "vector_store", "semantic_cache"}` status map (`"ok"`, `"disabled"`, or `"failed: <ExcType>: <msg>"`). | Probes `build_llm(s)`, lazy `build_embed(s)`, live `QdrantClient.get_collections()`, and `await cache.ping()`. Never raises. |

> **Note:** `get_query_summarizer()` calls `build_llm(settings)` using the primary `LLM_MODEL` rather than instantiating a separate model from `SUMMARIZER_MODEL` (so `SUMMARIZER_MODEL` is declared in `AppSettings`, but not yet substituted here).

## Connections & Data Flow
- **Upstream callers:**
  - `src/project6_1/__init__.py` (`main()` calls `run_startup_health_checks()`)
  - `scripts/chat.py` (`RagChat.__init__` calls `get_llm()`, `get_query_summarizer()`, `get_semantic_cache()`)
  - `tests/unit/test_provider_failures.py` (`test_startup_health_checks_report_every_component`)
- **Downstream calls:**
  - `core/config/settings.py` (`AppSettings`, `LLMProviderEnum`, `get_settings`, `reset_settings_cache`)
  - `core/logging/setup.py` (`get_logger`)
  - `domains/infrastructure/llm/factory.py` (`build_llm`)
  - `domains/infrastructure/llm/query_summarizer.py` (`LLMQuerySummarizer`)
  - `domains/infrastructure/cache/factory.py` (`build_semantic_cache`)
  - `domains/infrastructure/embed/factory.py` (`build_embed`, imported lazily inside `run_startup_health_checks`)
  - `qdrant_client.QdrantClient` (imported lazily inside `run_startup_health_checks`)

## How to Run
```bash
# Run startup health checks via the package CLI
uv run python -m project6_1

# Run unit tests covering startup health checks
uv run pytest tests/unit/test_provider_failures.py -k "health_checks" -v
```
