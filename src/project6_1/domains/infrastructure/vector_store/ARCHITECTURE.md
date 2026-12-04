# `src/project6_1/domains/infrastructure/vector_store/` — Vector Store & Filter Adapters

## Purpose
Implements the `BaseVectorStore` and `BaseMetadataFilterBuilder` ports for Qdrant (`QdrantVectorStore`, `QdrantFilterBuilder`), handling collection auto-provisioning, payload indexing, startup dimension validation, batched durable upserts, dense and RRF hybrid search, and allowlist-enforced case-insensitive metadata filtering.

## File-by-File Breakdown

| File | Key Symbols | Inputs / Outputs | Role |
| :--- | :--- | :--- | :--- |
| `builder.py` | `_resolve_attr()`, `build_provider_adapter()` | Registry, provider name, API key path, `AppSettings`, error class → adapter instance. | Validates vector-store registration (`VectorStoreProviderError`) and required API key (`APIKeyMissingError`). |
| `factory.py` | `VECTOR_STORE_REGISTRY = {"qdrant": QdrantVectorStore}`, `API_KEY_REQUIREMENTS = {"qdrant": "qdrant_api_key"}`, `build_vector_store(settings=None) -> BaseVectorStore`, `available_vector_store_providers()` | Reads `settings.vector_store_provider`; raises `VectorStoreProviderError` on unknown backends (never an LLM error). | Factory building the configured vector store. Note: `qdrant_api_key` is required by `API_KEY_REQUIREMENTS` even for local Qdrant unless overridden/set to a placeholder. |
| `filter_builder.py` | `QdrantFilterBuilder(BaseMetadataFilterBuilder)` (`NORMALIZED_SOURCE_FIELD = "_source_lower"`, `_CASE_INSENSITIVE_FIELDS = {"source": "_source_lower"}`, `build()`, `_match()`, `_range()`) | Raw filter dict → `qdrant_client.models.Filter \| None`. | Calls `parse_filter_conditions()` against `settings.allowed_metadata_filter_fields`, translates `eq`/`neq`/`in`/`nin`/`gt`/`gte`/`lt`/`lte` into `must`/`must_not`/`should`/range conditions, and matches `source` case-insensitively across both `source` and `_source_lower`. |
| `qdrant_store.py` | `QdrantVectorStore(BaseVectorStore)` (`PROVIDER = "qdrant"`, `SPARSE_VECTOR_NAME = "text_sparse"`, `UPSERT_BATCH_SIZE = 100`, `_ensure_collection()`, `_validate_collection_dimension()`, `_create_payload_indexes()`, `upsert()`, `search()`, `delete()`, `_validated_sparse()`) | `AppSettings`; `VectorDocument` / `SearchQuery` → `list[SearchResult]`. | Creates missing collection with cosine dense vectors + `"text_sparse"` sparse vectors and payload indexes (`INTEGER` for `page`/`chunk_index`, `KEYWORD` for others + `_source_lower`). Validates live collection vector size at init (`EmbeddingDimensionMismatchError`). Upserts in batches of 100 with `wait=True`, writes `_source_lower`, validates `UpdateStatus.COMPLETED`, and runs dense or RRF-fused hybrid `query_points()` stripping internal `_`-prefixed payload keys on return. |

## Connections & Data Flow
- **Upstream callers:** `domains/infrastructure/ingestion/service.py`, `evaluation/bootstrap.py`, `deep_evals_matric/bootstrap.py`, `scripts/chat.py`, `scripts/upload.py`, `scripts/verify_all.py`, `tests/unit/test_metadata_filter.py`, `tests/unit/test_provider_failures.py`.
- **Downstream calls:** `core/config/settings.py`, `core/exceptions/{base,vector_store}.py`, `core/logging/setup.py`, `domains/interfaces/{vector_store,metadata_filter}/base.py`, `qdrant_client`.

## How to Run
```bash
# Run metadata filter and vector store factory tests (offline)
uv run pytest tests/unit/test_metadata_filter.py tests/unit/test_provider_failures.py -k "filter or vector_store" -v

# Run full offline smoke test using in-memory QdrantClient
uv run python scripts/verify_all.py
```
