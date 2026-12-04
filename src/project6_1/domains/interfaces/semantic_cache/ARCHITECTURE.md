# `src/project6_1/domains/interfaces/semantic_cache/` — Semantic Cache Port

## Purpose
Defines the domain contract (`BaseSemanticCache`) and data shapes (`CacheHit`, `CacheEntry`) for embedding-based answer caching that short-circuits retrieval and LLM generation when a semantically similar query has already been answered within the same tenant/scope.

## File-by-File Breakdown

### `base.py`
| Symbol | Signature / Type | Inputs / Outputs | Role |
| :--- | :--- | :--- | :--- |
| `CacheHit` | `TypedDict` (`answer: str`, `similarity: float`, `cache_key: str`) | Returned on a lookup above similarity threshold. | Carries cached answer, cosine similarity score, and backend storage key. |
| `CacheEntry` | `TypedDict` (`query: str`, `answer: str`, `embedding: list[float]`) | Logical shape of a stored entry. | Documents cached record payload. |
| `BaseSemanticCache(ABC)` | Abstract base class | 4 async methods: `lookup(embedding, *, scope="default") -> CacheHit \| None`, `store(*, query, answer, embedding, scope="default") -> None`, `clear(scope="default") -> int`, `ping() -> bool` | Port contract implemented by `RedisSemanticCache`. |

## Connections & Data Flow
- **Upstream callers:** `core/dependency/providers.py` (`get_semantic_cache`, `run_startup_health_checks`), `domains/infrastructure/cache/*`, `scripts/chat.py`, `scripts/verify_all.py`, and `tests/unit/test_semantic_cache.py`.
- **Downstream calls:** Standard library only (`abc`, `typing`).

## How to Run
```bash
# Run semantic cache unit tests (uses fakeredis, no Redis server required)
uv run pytest tests/unit/test_semantic_cache.py -v
```
