# `src/project6_1/domains/infrastructure/cache/` — Semantic Cache Adapters

## Purpose
Implements the `BaseSemanticCache` port backed by Redis (`RedisSemanticCache`) with a factory registry (`CACHE_REGISTRY`). Accelerates repeated/paraphrased RAG queries by returning cached answers whose query embedding meets `CACHE_SIMILARITY_THRESHOLD`, degrading silently to cache misses on any Redis failure.

## File-by-File Breakdown

| File | Key Symbols | Inputs / Outputs | Role |
| :--- | :--- | :--- | :--- |
| `__init__.py` | Re-exports `RedisSemanticCache`, `available_cache_providers`, `build_semantic_cache` | Package facade | Public export surface. |
| `factory.py` | `CACHE_REGISTRY = {"redis": RedisSemanticCache}`, `build_semantic_cache(settings=None) -> BaseSemanticCache \| None`, `available_cache_providers() -> tuple[str, ...]` | Reads `settings.cache_enabled` and `settings.cache_provider`; returns `None` when disabled or raises `ConfigError` on unknown provider. | Factory for semantic cache backend. |
| `redis_cache.py` | `RedisSemanticCache(BaseSemanticCache)` (`PROVIDER = "redis"`), `_LOOKUP_FAILURE_ALERT_THRESHOLD = 5`, `_CAP_LOCK_TTL_SECONDS = 10`, `_RELEASE_LOCK_LUA` | Takes `AppSettings` and optional injected `aioredis.Redis` client (used by tests with `fakeredis`). | Stores entries as Redis HASH keys `{namespace}:{scope}:{uuid}` with `payload` JSON, float32 `emb` blob, and `scope` tag + TTL (`CACHE_TTL_SECONDS`). Lookup tries RediSearch HNSW KNN (`@scope:{...} =>[KNN 1 @emb $vec]`) when module is available and falls back to bounded `SCAN` (`<= CACHE_MAX_SCAN_KEYS`) + numpy cosine similarity. Enforces `CACHE_MAX_ENTRIES_PER_SCOPE` under a distributed `SET NX EX` lock (`{namespace}:{scope}:cap-lock`, released via compare-and-delete Lua script), evicting lowest-TTL keys first. Backward-compatible with legacy JSON STRING keys. Raises an `error`-level alert after 5 consecutive lookup failures. |

## Connections & Data Flow
- **Upstream callers:** `core/dependency/providers.py` (`get_semantic_cache`, `run_startup_health_checks`), `scripts/chat.py`, `scripts/verify_all.py`, `tests/unit/test_semantic_cache.py`.
- **Downstream calls:** `core/config/settings.py`, `core/exceptions/base.py` (`ConfigError`), `core/logging/setup.py`, `domains/interfaces/semantic_cache/base.py`, `redis.asyncio`, `redis.commands.search` (optional), `numpy`.

## How to Run
```bash
# Run Redis semantic cache unit tests against fakeredis
uv run pytest tests/unit/test_semantic_cache.py -v
```
