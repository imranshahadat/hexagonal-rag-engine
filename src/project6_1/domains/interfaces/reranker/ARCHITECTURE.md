# `src/project6_1/domains/interfaces/reranker/` — Document Reranker Port

## Purpose
Defines the domain contract (`BaseReranker`) and request/response structures (`RerankRequest`, `RerankResult`) for re-scoring and reordering candidate vector-search passages by relevance to a query.

## File-by-File Breakdown

### `base.py`
| Symbol | Signature / Type | Inputs / Outputs | Role |
| :--- | :--- | :--- | :--- |
| `RerankRequest` | `TypedDict` (`query: str`, `documents: list[str]`) | Search query + candidate passage texts. | Standardized input payload for reranker adapters. |
| `RerankResult` | `TypedDict` (`document: str`, `score: float`, `index: int`) | Passage text, float relevance score, and rank index. | Standardized reranked hit returned by adapters. |
| `BaseReranker(ABC)` | Abstract `async rerank(request: RerankRequest, *, top_k: int \| None = None) -> list[RerankResult]` | `RerankRequest` + optional `top_k` → ordered `list[RerankResult]`. | Port contract implemented by `BaseLangChainReranker` / `CohereReranker`. |

> **Subtle Indexing Detail:** `RerankResult["index"]` is documented as "its new rank" (`0 = most relevant` in `CohereReranker._rerank_sync()`), **not** the document's original index in `request["documents"]`. Note that `scripts/chat.py` line 194 indexes `results[r["index"]]`, which assumes original indices if `CohereReranker` returns sequential `0..top_k-1`.

## Connections & Data Flow
- **Upstream callers:** `domains/infrastructure/reranker/*`, `scripts/chat.py`, `scripts/verify_all.py`, `scripts/verify_reranker.py`, and `tests/unit/test_reranker.py`.
- **Downstream calls:** Standard library only (`abc`, `typing`).

## How to Run
```bash
# Run reranker unit tests (offline)
uv run pytest tests/unit/test_reranker.py -v
```
