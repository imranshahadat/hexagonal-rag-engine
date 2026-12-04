# `tests/unit/` — Hermetic Unit Tests

## Purpose
Provides fast, offline, deterministic unit tests for every core primitive and infrastructure adapter in `src/project6_1/`. Strips shell config environment variables via an `autouse` fixture in `conftest.py` so every unit test runs against known code defaults.

## File-by-File Breakdown

| File | Primary Target Under Test | Key Coverage |
| :--- | :--- | :--- |
| `__init__.py` | Package marker (empty) | Enables package resolution. |
| `conftest.py` | `_ISOLATED_ENV_VARS` (38 env vars), `_isolate_config_env` (`autouse=True`) | Removes app-config env vars from the shell while preserving API keys for optional live checks. |
| `test_base.py` | `domains/infrastructure/embed/base.py::BaseLangChainEmbed` | Initialization, async embedding generation, retry on `LLMRateLimitError`, max-retry exhaustion (`call_count == 2`). |
| `test_embedding.py` | `domains/infrastructure/embed/gemini_embed.py::GeminiEmbeddingModel` | Stubs `langchain_google_genai.GoogleGenerativeAIEmbeddings` in `sys.modules` to verify float vector return. |
| `test_gemini_embed.py` | `domains/infrastructure/embed/gemini_embed.py::GeminiEmbeddingModel` | Verifies missing SDK (`sys.modules["langchain_google_genai"] = None`) raises `LLMError` mentioning `langchain-google-genai` and `uv sync`. |
| `test_exceptions.py` | `core/exceptions/{base,llm}.py` | Verifies `AppError`, `ConfigError`, `APIKeyMissingError`, `ProviderError`, and full `LLMError` inheritance tree + attributes. |
| `test_guard.py` | `core/security/guard.py`, `domains/infrastructure/ingestion/upload.py::validate_url_safety` | Tests 7 secret shapes, prompt-injection scoring, `sanitize_chunks` in-place withholding, and SSRF rejection (`http://`, embedded creds, `localhost`, `127.0.0.1`, `169.254.169.254`, private RFC1918 IPs, `.internal`). |
| `test_ingestion_service.py` | `domains/infrastructure/ingestion/{upload,factory,service}.py` | Bytes/path/directory staging, duplicate filename renaming, magic-byte spoofing rejection, path-traversal sanitization, size limits, factory registry, `IngestionService.ingest()`, and `ingest_and_index()`. |
| `test_ingestion_splitter.py` | `domains/infrastructure/ingestion/splitter.py::RecursiveSplitter` | Chunk sizing, overlap, word-boundary preservation, small vs large markdown table header repetition, deterministic IDs, and min-size clamping. |
| `test_mcp_agent.py` | `domains/infrastructure/mcp_github/{agent,client,scanner}.py` | 13 async tests covering `HR_TOOL_ALLOWLIST`, poisoned tool descriptions, prompt refusal, foreign owner/query args gate, query re-scoping, duplicate-call cap, rug-pull detection, destructive tool denial, secret redaction, iteration limit, tool output truncation, and `<tool_output>` untrusted notice. |
| `test_metadata_filter.py` | `domains/interfaces/metadata_filter/base.py`, `domains/infrastructure/vector_store/filter_builder.py` | `parse_filter_conditions` shorthand/operators/errors and `QdrantFilterBuilder` (`must`, `must_not`, `should`, ranges, case-insensitive `source` via `_source_lower`, empty allowlist). |
| `test_provider_failures.py` | `llm/factory.py`, `embed/factory.py`, `vector_store/factory.py`, `embed/cached_embed.py`, `core/config/settings.py`, `core/logging/setup.py`, `core/dependency/providers.py` | **Critical parity gate** `test_llm_registry_covers_every_enum_value`, unknown providers, missing API keys, chat-only embed rejection, `VectorStoreProviderError`, `LLMAuthError` mapping, `APP_ENV=prod` localhost guard, `CachedEmbed` hit/LRU eviction, log redaction, and `run_startup_health_checks()`. |
| `test_qdrant_store.py` | *(Empty file)* | Placeholder with no tests currently implemented. |
| `test_query_summarizer.py` | `domains/infrastructure/llm/query_summarizer.py`, `core/config/settings.py` | Disabled/short-query passthrough, long-query condensation, prefix stripping, word-cap truncation, fallback on `FailingLLM`, and `AppSettings` defaults & env overrides. |
| `test_reranker.py` | `domains/infrastructure/reranker/{base,factory}.py`, `interfaces/reranker/base.py` | TypedDict shapes, `top_k` & ordering, settings fallback, retry on `LLMRateLimitError`, Cohere registration, unknown provider rejection. |
| `test_retry.py` | `core/resilience/retry.py::with_retry` | Retries on `LLMRateLimitError` / `LLMConnectionError`, immediate fail on `LLMAuthError` / `LLMInvalidRequestError`, exhaustion re-raise. |
| `test_semantic_cache.py` | `domains/infrastructure/cache/redis_cache.py::RedisSemanticCache` | Uses `fakeredis` to test exact/near/miss/best-of-many lookups, scope isolation, dimension mismatch, zero vectors, TTL expiry, scope-cap eviction, broken-client degradation, corrupt entry skipping, `clear()`, and `ping()`. |
| `verify_embedding.py` | Standalone manual script (not collected by pytest) | Calls `build_embed().generate_embedding(...)`. **Known bug:** line 8 computes `_SRC = Path(__file__).resolve().parent / "src"` (missing `.parent.parent`), so running directly without the package installed fails to find `src/`. |

## Connections & Data Flow
- **Upstream callers:** `make test`, `uv run pytest tests/unit`.
- **Downstream calls:** `src/project6_1/*` (no network, no real Qdrant, no real Redis).

## How to Run
```bash
# Run all unit tests
uv run pytest tests/unit -v

# Run a single unit test module
uv run pytest tests/unit/test_provider_failures.py -v
```
