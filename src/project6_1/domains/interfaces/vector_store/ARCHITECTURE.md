# `src/project6_1/domains/interfaces/vector_store/` — Vector Store Port

## Purpose
Defines the domain contract (`BaseVectorStore`) and data transfer structures (`VectorDocument`, `SearchQuery`, `SearchResult`) for upserting embedded chunks, running filtered similarity/hybrid searches, and deleting points by ID (used during batch rollback).

## File-by-File Breakdown

### `base.py`
| Symbol | Signature / Type | Inputs / Outputs | Role |
| :--- | :--- | :--- | :--- |
| `VectorDocument` | `TypedDict` (`id: str`, `text: str`, `embedding: list[float]`, `metadata: dict[str, Any]`) | Embedded chunk record to persist. | Optional `metadata["sparse_embedding"] = {"indices": [...], "values": [...]}` is consumed by hybrid-capable stores like Qdrant. |
| `SearchQuery` | `TypedDict` (`query_embedding: list[float]`, `top_k: int`, `filter: dict[str, Any] \| None`) | Query vector, result count, and optional raw metadata filter dict. | Passed to `BaseVectorStore.search()`. Qdrant also reads optional untyped key `sparse_query_embedding` via `query.get(...)`. |
| `SearchResult` | `TypedDict` (`id: str`, `score: float`, `text: str`, `metadata: dict[str, Any]`) | Single retrieved hit. | Returned in ranked order by `search()`. |
| `BaseVectorStore(ABC)` | Abstract base class | 3 async methods: `upsert(documents: list[VectorDocument]) -> None`, `search(query: SearchQuery) -> list[SearchResult]`, `delete(ids: list[str]) -> None` | Port implemented by `QdrantVectorStore` and in-memory test fakes (`MemoryVectorStore`, `FakeVectorStore`). |

## Connections & Data Flow
- **Upstream callers:** `domains/infrastructure/vector_store/*`, `domains/infrastructure/ingestion/service.py`, `evaluation/agent.py`, `scripts/chat.py`, `scripts/upload.py`, `scripts/verify_all.py`, `tests/integration/test_integration_pipeline.py`, and `tests/unit/test_ingestion_service.py`.
- **Downstream calls:** Standard library only (`abc`, `typing`).

## How to Run
```bash
# Run integration pipeline and vector store factory tests
uv run pytest tests/integration/test_integration_pipeline.py tests/unit/test_provider_failures.py -k "vector_store or pipeline or search or rollback" -v
```
