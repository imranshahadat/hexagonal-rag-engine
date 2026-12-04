# `tests/integration/` — End-to-End Pipeline Integration Tests

## Purpose
Verifies the real multi-stage RAG ingestion and retrieval wiring (`stage_upload -> loader -> RecursiveSplitter -> point_id_from -> batch embed -> upsert -> search` plus batch-level rollback on indexing failure) completely offline by pairing the real `IngestionService` with lightweight deterministic fakes (`HashEmbed` and `MemoryVectorStore`).

## File-by-File Breakdown

| File | Key Symbols | Inputs / Outputs | Role |
| :--- | :--- | :--- | :--- |
| `__init__.py` | Empty package marker | — | Marks `tests.integration` as a package. |
| `test_integration_pipeline.py` | `HashEmbed(BaseEmbed)`, `MemoryVectorStore(BaseVectorStore)` (supports `fail_next_upsert_on_batch`), `settings` fixture, `make_service()`, `paragraph()`, plus end-to-end tests including rollback (`test_rollback_failure_does_not_mask_original_error`) and metadata propagation (`test_chunk_metadata_flows_into_search_results`) | Ingests synthetic multi-paragraph documents into `tmp_path` uploads dir and asserts search/upsert/rollback invariants. | Proves `IngestionService.ingest_and_index()` rolls back already-upserted batches when a subsequent batch fails, never masks the original `IndexingError` if `delete()` also fails, and preserves `source`, `file_type`, and `parent_document_id` metadata end to end. |

## Connections & Data Flow
- **Upstream callers:** `make test`, `uv run pytest tests/integration`.
- **Downstream calls:** `core/config/settings.py`, `core/exceptions/ingestion.py` (`IndexingError`), `domains/infrastructure/ingestion/service.py` (`IngestionService`), `domains/interfaces/{embed,vector_store}/base.py`.

## How to Run
```bash
# Run integration pipeline tests (offline, fast)
uv run pytest tests/integration -v
```
