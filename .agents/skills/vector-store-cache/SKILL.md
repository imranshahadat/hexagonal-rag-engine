---
name: vector-store-cache
description: >-
  Use when adding or modifying vector stores (Qdrant, Pinecone), hybrid RRF
  search, metadata filter allowlists/builders, or the Redis semantic cache
  (RediSearch KNN, bounded SCAN, eviction locks) in `llm_fabric_errors`.
---

# Skill: Vector Store, Metadata Filters & Semantic Cache (`llm_fabric_errors`)

## Exact Files Owned by This Workflow

| Subsystem | Port (`domains/interfaces/`) | Adapters (`domains/infrastructure/`) | Core Support (`core/`) |
| :--- | :--- | :--- | :--- |
| **Vector Store** | `vector_store/base.py` (`BaseVectorStore`, `VectorDocument`, `SearchQuery`, `SearchResult`) | `vector_store/{builder,factory,qdrant_store}.py` | `exceptions/vector_store.py`, `config/settings.py`, `dependency/providers.py` |
| **Metadata Filter** | `metadata_filter/base.py` (`BaseMetadataFilterBuilder`, `MetadataFilterError`, `SUPPORTED_OPERATORS`, `parse_filter_conditions`) | `vector_store/filter_builder.py` (`QdrantFilterBuilder`) | `settings.allowed_metadata_filter_fields` |
| **Semantic Cache** | `semantic_cache/base.py` (`BaseSemanticCache`, `CacheHit`, `CacheEntry`) | `cache/{__init__,factory,redis_cache}.py` (`RedisSemanticCache`) | `config/settings.py`, `dependency/providers.py` |

## Key Design Contracts

### Qdrant Vector Store (`vector_store/qdrant_store.py` & `filter_builder.py`)
- **Collection schema:** Unnamed cosine dense vector (`size=QDRANT_DIMENSION`) + named sparse vector `"text_sparse"` (`SPARSE_VECTOR_NAME`).
- **Payload indexes:** Provisioned at collection creation (`INTEGER` for `page`, `chunk_index`; `KEYWORD` for other allowlisted fields + `_source_lower`).
- **Case-insensitive `source` filtering:** On `upsert()`, `qdrant_store.py` writes `_source_lower = source.lower()`. `QdrantFilterBuilder._match()` matches `source == value OR _source_lower == value.lower()`. On `search()`, all `_`-prefixed payload fields are stripped before returning `SearchResult`.
- **Durability & validation:** Startup validates live collection dimension (`EmbeddingDimensionMismatchError`); `upsert()` sends batches of `UPSERT_BATCH_SIZE = 100` with `wait=True` and asserts `UpdateStatus.COMPLETED`.
- **Hybrid search:** Triggered when `query.get("sparse_query_embedding")` is valid (`{"indices": [...], "values": [...]}`); fuses dense + `"text_sparse"` via `models.Fusion.RRF`. Invalid sparse payloads degrade to dense-only with a warning.
- **Factory error isolation:** Unknown vector stores raise `VectorStoreProviderError` (never `LLMError`).

### Redis Semantic Cache (`cache/redis_cache.py`)
- **Key format:** `{namespace}:{scope}:{uuid}` HASH with `payload` (JSON), `emb` (float32 bytes), `scope` (TAG), and TTL `CACHE_TTL_SECONDS`. Legacy JSON STRING entries remain readable.
- **Two-tier lookup:** RediSearch HNSW KNN (`@scope:{...} =>[KNN 1 @emb $vec]`) when RediSearch is available; bounded `SCAN` (`<= CACHE_MAX_SCAN_KEYS`) + numpy cosine similarity otherwise.
- **Scope cap eviction:** Enforces `CACHE_MAX_ENTRIES_PER_SCOPE` under a distributed `SET NX EX` lock (`{namespace}:{scope}:cap-lock`, released via compare-and-delete Lua script `_RELEASE_LOCK_LUA`), evicting lowest-TTL entries first.
- **Graceful degradation:** Redis errors NEVER fail user requests — `lookup()` returns `None` and escalates to an `error`-level log after `_LOOKUP_FAILURE_ALERT_THRESHOLD = 5` consecutive failures.

## Exact Checklist: Add a New Vector Store (e.g., Pinecone)

1. `pyproject.toml`: Add optional extra (settings already stub `pinecone_api_key` and `pinecone_index_name` in `settings.py#L166-L169`).
2. Create `vector_store/<name>_store.py` (`BaseVectorStore`) and companion `BaseMetadataFilterBuilder` consuming `parse_filter_conditions()`.
3. Register in `vector_store/factory.py` (`VECTOR_STORE_REGISTRY`, `API_KEY_REQUIREMENTS`).
4. Update `core/dependency/providers.py::run_startup_health_checks()` (currently hardcodes `QdrantClient`).
5. Add unit tests (metadata filter + factory) and run `tests/integration/test_integration_pipeline.py`.

## Known Gotchas

- `APP_ENV` in `{"prod", "production", "staging"}` raises `ConfigError` if `QDRANT_URL` or `REDIS_URL` points to localhost (`settings.py#L306-L330`).
- `vector_store/factory.py` requires `qdrant_api_key` in `API_KEY_REQUIREMENTS` even when connecting to local Qdrant.
- `tests/unit/test_qdrant_store.py` is currently empty — add Qdrant-specific unit tests there when modifying `qdrant_store.py`.

## Verification Commands

```bash
uv run pytest tests/unit/test_metadata_filter.py tests/unit/test_semantic_cache.py tests/unit/test_provider_failures.py tests/integration/test_integration_pipeline.py -v
uv run python scripts/verify_all.py
```
