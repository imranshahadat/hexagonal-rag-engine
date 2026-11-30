# Fix Log — 30 reported issues

All fixes verified with `pytest` (155 tests pass), `ruff check` (clean),
and a smoke run of `python -m project6_1` (startup health checks).

| # | Priority | Fix summary | Files |
|---|----------|-------------|-------|
| 1 | P0 | Rewrote `example.env` to mirror `settings.py` aliases 1:1 (`EMBED_PROVIDER`, `INGEST_CHUNK_SIZE`, `QDRANT_*`, …); removed variables that don't exist in settings | `example.env` |
| 2 | P0 | Registered all six enum providers in `LLM_REGISTRY`; added `openai_chat.py` (ChatOpenAI), `cohere_chat.py` (ChatCohere) and `fake_chat.py` adapters; `cohere_api_key` added to `API_KEY_REQUIREMENTS` | `llm/factory.py`, `llm/openai_chat.py`, `llm/cohere_chat.py`, `llm/fake_chat.py` |
| 3 | P0 | Explicit pre-check that the configured embed provider exists in `EMBED_REGISTRY` before instantiation, with a precise error for chat-only providers | `embed/factory.py` |
| 4 | P0 | New `VectorStoreProviderError` used by the vector-store factory instead of the LLM-flavoured error | `core/exceptions/vector_store.py`, `vector_store/factory.py` |
| 5 | P0 | All real-looking key fragments in `example.env` replaced with `your-key-here` placeholders | `example.env` |
| 6 | P0 | Semantic cache lookup: RediSearch KNN vector search when the module is available; bounded SCAN fallback (≤ `CACHE_MAX_SCAN_KEYS` keys) otherwise. No more unbounded O(n) scans | `cache/redis_cache.py`, `settings.py` |
| 7 | P0 | `ingest_and_index` is now batch-transactional: on failure the already-upserted points are deleted (best-effort) and an `IndexingError` is raised | `ingestion/service.py`, `core/exceptions/ingestion.py` |
| 8 | P0 | Robust `point_id_from()`: handles dashed UUIDs, bare 32-hex, and folds arbitrary IDs into deterministic UUIDv5 | `ingestion/shared.py` |
| 9 | P0 | Filenames sanitized + defense-in-depth check that staged paths never leave the upload dir (regression test added) | `ingestion/upload.py` |
| 10 | P0 | OCR implemented for image-only PDF pages (`INGEST_ENABLE_OCR`, `INGEST_OCR_LANGUAGE/DPI` honored; graceful skip when tesseract is missing). Setting and loader no longer contradict | `ingestion/pdf_loader.py` |
| 11 | P1 | Verified `LLMProviderError` inherits from `LLMError` (already consistent in current code — no change needed) | `core/exceptions/llm.py` |
| 12 | P1 | Startup validation compares the live Qdrant collection's vector size with `QDRANT_DIMENSION`; mismatches raise `EmbeddingDimensionMismatchError` at init instead of failing at insert time | `vector_store/qdrant_store.py` |
| 13 | P1 | Duplicate `ttest_settings.py` deleted; content merged into `test_settings.py` (also fixed a wrong default-provider assertion) | `tests/unit/test_settings.py` |
| 14 | P1 | New integration suite: upload → index → search end-to-end, batch-size honoring, rollback paths | `tests/integration/test_integration_pipeline.py` (new) |
| 15 | P1 | Magic-byte (file signature) verification for PDF/OOXML uploads; spoofed extensions rejected | `ingestion/upload.py` |
| 16 | P1 | `_INDEX_BATCH_SIZE` moved to `AppSettings.ingest_batch_size` (`INGEST_BATCH_SIZE`) | `settings.py`, `ingestion/service.py` |
| 17 | P1 | `run_startup_health_checks()` checks LLM/embed/vector-store/Redis and is wired to `python -m project6_1` | `core/dependency/providers.py`, `__init__.py`, `__main__.py` |
| 18 | P1 | Commented-out code removed (factories, retry); all `.DS_Store` files deleted; `.DS_Store` + `.venv/` gitignored | multiple, `.gitignore` |
| 19 | P1 | `APP_ENV` profile: dev keeps localhost defaults; staging/prod reject localhost service URLs at startup with a clear `ConfigError` | `settings.py` |
| 20 | P1 | structlog redaction processor: sensitive keys and secret-shaped substrings (sk-…, AKIA…, Bearer …) become `[REDACTED]` | `core/logging/setup.py` |
| 21 | P2 | `Dockerfile` (uv-based, tesseract included) + `docker-compose.yml` (Qdrant, Redis Stack with RediSearch, app, test runner) | `Dockerfile`, `docker-compose.yml` (new) |
| 22 | P2 | GitHub Actions CI: ruff lint+format, pyright strict, pytest with coverage | `.github/workflows/ci.yml` (new) |
| 23 | P2 | `CachedEmbed` LRU layer in front of every embed provider (`EMBED_CACHE_ENABLED`, `EMBED_CACHE_SIZE`) | `embed/cached_embed.py` (new), `embed/factory.py`, `settings.py` |
| 24 | P2 | Removed `type: ignore[call-arg]` in the LLM builder by typing the registry as `Callable[[AppSettings], T]`. Note: the remaining pyright findings (354, identical to the pre-fix baseline) come from missing type stubs of qdrant-client/redis/pymupdf, not from application code | `llm/builder.py` |
| 25 | P2 | README rewritten: accurate provider list and an explicit note that provider selection is configuration, not automatic runtime failover | `README.md` |
| 26 | P2 | Retry decorator cleaned: comments removed, behaviour documented (rate-limit/connection retried; auth/invalid-request never) | `core/resilience/retry.py` |
| 27 | P2 | DATABASE_URL block removed from env example; docker-compose `${DATABASE_URL}` substitution pattern documented instead | `example.env` |
| 28 | P2 | Qdrant payload indexes created for the allowlisted filter fields at collection setup, so query-time filters hit an index instead of a scan | `vector_store/qdrant_store.py` |
| 29 | P2 | `test_provider_failures.py`: unknown providers, missing API keys, spoofed-extension rejection, auth-error mapping, production-profile rejection, embed-cache behaviour, log redaction, health-check statuses | `tests/unit/test_provider_failures.py` (new) |
| 30 | P2 | Infra `_base.py` → `base.py`, `_builder.py` → `builder.py` everywhere; `vercel_ai` extra renamed to `vercel` (pyproject + code references) | multiple, `pyproject.toml` |

## New settings (all documented in `example.env`)

- `APP_ENV` — dev / staging / prod profile
- `INGEST_BATCH_SIZE` — chunks embedded per upsert round
- `CACHE_USE_REDIS_SEARCH`, `CACHE_MAX_SCAN_KEYS` — cache lookup strategy
- `EMBED_CACHE_ENABLED`, `EMBED_CACHE_SIZE` — embedding cache

## Verification

```
pytest tests -q          # 155 passed
ruff check src tests     # all checks passed
ruff format --check      # clean
python -m project6_1     # health checks run and report per-component status
```
