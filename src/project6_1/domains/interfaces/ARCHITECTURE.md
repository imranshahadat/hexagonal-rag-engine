# `src/project6_1/domains/interfaces/` — Domain Ports (Abstract Contracts)

## Purpose
Houses all provider-agnostic **Ports** (ABCs and `TypedDict` data transfer objects) for the hexagonal architecture. Every module here is pure Python with zero third-party SDK dependencies and zero imports from `core/` or `infrastructure/`, enabling hermetic unit testing and swappable vendor adapters.

## Subdirectories

| Directory | Port ABC(s) | Data Shapes | Documentation |
| :--- | :--- | :--- | :--- |
| `llm/` | `BaseLLM` | `Message` | [`llm/ARCHITECTURE.md`](./llm/ARCHITECTURE.md) |
| `embed/` | `BaseEmbed` | `EmbedRequest` | [`embed/ARCHITECTURE.md`](./embed/ARCHITECTURE.md) |
| `vector_store/` | `BaseVectorStore` | `VectorDocument`, `SearchQuery`, `SearchResult` | [`vector_store/ARCHITECTURE.md`](./vector_store/ARCHITECTURE.md) |
| `reranker/` | `BaseReranker` | `RerankRequest`, `RerankResult` | [`reranker/ARCHITECTURE.md`](./reranker/ARCHITECTURE.md) |
| `ingestion/` | `BaseLoader`, `BaseSplitter` | `SourceFile`, `Document`, `Chunk`, `IngestionResult` | [`ingestion/ARCHITECTURE.md`](./ingestion/ARCHITECTURE.md) |
| `semantic_cache/` | `BaseSemanticCache` | `CacheHit`, `CacheEntry` | [`semantic_cache/ARCHITECTURE.md`](./semantic_cache/ARCHITECTURE.md) |
| `metadata_filter/` | `BaseMetadataFilterBuilder` | `MetadataFilterError`, `SUPPORTED_OPERATORS`, `parse_filter_conditions()` | [`metadata_filter/ARCHITECTURE.md`](./metadata_filter/ARCHITECTURE.md) |
| `query_summarizer/` | `BaseQuerySummarizer` | `SummarizedQuery` | [`query_summarizer/ARCHITECTURE.md`](./query_summarizer/ARCHITECTURE.md) |

## Connections & Data Flow
- **Upstream callers:** Implemented by `domains/infrastructure/*`; typed against by `core/dependency/providers.py`, `evaluation/agent.py`, `scripts/chat.py`, `scripts/upload.py`, `scripts/verify_all.py`, and `tests/*`.
- **Downstream calls:** Standard library only (`abc`, `typing`).

## How to Run
```bash
# Strict type check all domain interfaces
uv run pyright src/project6_1/domains/interfaces

# Run contract/unit tests exercising the interfaces
uv run pytest tests/unit/test_reranker.py tests/unit/test_metadata_filter.py tests/unit/test_query_summarizer.py tests/unit/test_semantic_cache.py -v
```
