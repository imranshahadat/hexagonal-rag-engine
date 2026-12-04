"""Redis-backed semantic cache.

Stores query/answer pairs in Redis (self-hosted or Redis Cloud — point
REDIS_URL at your Cloud endpoint, e.g.
``rediss://default:<password>@<host>:<port>``).

Lookup strategy (fast path first):

* **RediSearch vector search** — when the RediSearch module is available
  (Redis Stack, Redis Cloud with search) each entry is a small HASH with
  a float32 ``emb`` blob and lookups run a KNN query against a per-
  namespace index. This is O(log n), never scans.
* **Bounded SCAN fallback** — on Redis plans without the search module
  the lookup scans at most ``CACHE_MAX_SCAN_KEYS`` keys per scope and
  scores them in-process with numpy cosine similarity. The bound keeps
  latency predictable and prevents memory exhaustion on huge scopes;
  the scope cap (``CACHE_MAX_ENTRIES_PER_SCOPE``) keeps the miss rate
  low in practice.

Storage format: one Redis key per entry, ``{namespace}:{scope}:{uuid}``,
type HASH with fields ``payload`` (JSON: query, answer) and ``emb``
(float32 blob), expiry = CACHE_TTL_SECONDS. Legacy entries written by
older versions (plain JSON strings) are still readable.

Redis is treated as an optimization, never a dependency: any Redis
error is logged and turned into a miss so the request still succeeds.
"""

from __future__ import annotations

import json
import re
import uuid
from contextlib import suppress
from typing import Any, cast

import numpy as np
import redis.asyncio as aioredis
from numpy.typing import NDArray

from ....core.config.settings import AppSettings
from ....core.logging.setup import get_logger
from ....core.observability import trace_span
from ...interfaces.semantic_cache.base import BaseSemanticCache, CacheHit

# After this many consecutive lookup failures the cache is almost certainly
# misconfigured or down; one `error`-level alert is raised per failure
# streak so operators see it (a `warning` per miss is too easy to miss).
_LOOKUP_FAILURE_ALERT_THRESHOLD = 5

# TTL for the distributed scope-cap lock. One worker trims at a time; if
# the holder dies the lock evaporates and the next store retries.
_CAP_LOCK_TTL_SECONDS = 10

# Compare-and-delete: release the cap lock only if this worker still owns
# it (guards against deleting a lock that expired and was re-taken).
_RELEASE_LOCK_LUA = (
    "if redis.call('get', KEYS[1]) == ARGV[1] then "
    "return redis.call('del', KEYS[1]) else return 0 end"
)


class RedisSemanticCache(BaseSemanticCache):
    """Semantic cache backed by Redis, scoped and TTL-limited."""

    PROVIDER = "redis"

    def __init__(self, settings: AppSettings, client: aioredis.Redis | None = None) -> None:
        self._settings = settings
        self._log = get_logger().bind(component="semantic_cache", provider=self.PROVIDER)
        # An injected client (tests, custom pools) wins over building one.
        self._client = client or aioredis.from_url(
            settings.redis_url,
            decode_responses=False,
            socket_timeout=5.0,
            socket_connect_timeout=5.0,
        )
        # KNN availability is probed once and cached for the process.
        self._search_checked = False
        self._search_ok = False
        self._index_dim = 0
        # Consecutive lookup failures (reset on the first success).
        self._lookup_failures = 0

    # ---- keys and indexing ---------------------------------------------------

    def _key(self, scope: str) -> str:
        """Prefix that every entry of one scope shares."""
        return f"{self._settings.cache_namespace}:{scope}"

    def _scope_pattern(self, scope: str) -> str:
        """Return the SCAN pattern that covers every key in one scope."""
        return f"{self._key(scope)}:*"

    def _index_name(self) -> str:
        """One RediSearch index per namespace covers every scope in it."""
        return f"{self._settings.cache_namespace}:idx"

    async def _ensure_search_index(self, dim: int) -> bool:
        """Create the KNN index if the RediSearch module is available.

        Returns True when lookups can use vector search. The check runs
        once per process; a module-free Redis (many managed plans) simply
        keeps the bounded-scan fallback.
        """
        if not self._settings.cache_use_redis_search:
            return False
        if self._search_checked:
            return self._search_ok and self._index_dim == dim

        self._search_checked = True
        try:
            from redis.commands.search.field import VectorField
            from redis.commands.search.index_definition import IndexDefinition, IndexType

            # redis-py's RediSearch commands ship no usable type stubs.
            search_client = cast("Any", self._client.ft(self._index_name()))
            await search_client.create_index(
                fields=[
                    VectorField(
                        "emb",
                        "HNSW",
                        {"TYPE": "FLOAT32", "DIM": dim, "DISTANCE_METRIC": "COSINE"},
                    ),
                ],
                definition=IndexDefinition(
                    prefix=[f"{self._key('')}:*"], index_type=IndexType.HASH
                ),
            )
            self._search_ok = True
            self._index_dim = dim
            self._log.info("cache_vector_index_created", index=self._index_name(), dim=dim)
        except Exception as exc:
            # No RediSearch module (or an older index shape) — scan fallback.
            self._search_ok = False
            self._log.info(
                "cache_vector_search_unavailable",
                error=f"{type(exc).__name__}: {exc}",
            )
        return self._search_ok

    # ---- storage helpers -----------------------------------------------------

    async def _scan_keys(self, scope: str, *, limit: int | None = None) -> list[bytes]:
        """Collect cache *entry* keys in one scope as plain bytes.

        ``limit`` bounds the scan (default: ``cache_max_scan_keys``) so a
        lookup can never walk an unbounded keyspace; pass ``limit=None``
        for admin operations (clear, cap enforcement) that must see all.

        Internal bookkeeping keys (the ``cap-lock``) share the scope
        prefix but are not entries; they are excluded here so every
        consumer counts entries only.
        """
        max_keys = self._settings.cache_max_scan_keys if limit is None else limit
        lock_key = f"{self._key(scope)}:cap-lock".encode()
        iterator = cast(
            "Any",
            self._client.scan_iter(  # pyright: ignore[reportUnknownMemberType]
                match=self._scope_pattern(scope), count=min(max_keys, 100)
            ),
        )
        keys: list[bytes] = []
        truncated = False
        async for key in iterator:
            if key == lock_key:
                continue
            if len(keys) >= max_keys:
                truncated = True
                break
            keys.append(key)
        if truncated:
            self._log.warning(
                "cache_scan_truncated",
                scope=scope,
                examined=len(keys),
                limit=max_keys,
            )
        return keys

    async def _release_lock(self, lock_key: str, token: str) -> None:
        """Release the cap lock only if this worker still owns it.

        Primary path is the compare-and-delete Lua script; some Redis
        deployments and test fakes don't support EVAL, so fall back to a
        token-guarded GET+DEL (non-atomic but still ownership-checked).
        """
        with suppress(Exception):
            released = await cast("Any", self._client.eval(_RELEASE_LOCK_LUA, 1, lock_key, token))
            if int(released) == 1:
                return
        # EVAL unavailable (or returned 0 = not ours anymore): fallback.
        with suppress(Exception):
            current = await cast("Any", self._client).get(lock_key)
            if current in (token, token.encode()):
                await self._client.delete(lock_key)

    async def _load_entries(self, keys: list[bytes]) -> list[dict[str, Any] | None]:
        """Read one entry per key. Handles HASH (current) and STRING (legacy)."""
        if not keys:
            return []

        types: list[bytes] = []
        for key in keys:
            types.append(cast("bytes", await self._client.type(key)))

        entries: list[dict[str, Any] | None] = []
        # Casting the client (not the member access) silences the sync/async
        # union stubs while keeping the calls awaitable and untyped-Any.
        hgetall = cast("Any", self._client).hgetall
        for key, kind in zip(keys, types, strict=True):
            if kind == b"hash":
                # decode_responses=False guarantees bytes; the stubs widen to
                # bytes|str — narrow at this one boundary.
                raw_hash = cast("dict[bytes, bytes]", await hgetall(key))
                entries.append(self._decode_hash(raw_hash))
            elif kind == b"string":
                raw = cast("bytes | None", await self._client.get(key))
                entries.append(self._decode_legacy_string(raw, key=key))
            else:
                entries.append(None)
        return entries

    async def lookup(self, embedding: list[float], *, scope: str = "default") -> CacheHit | None:
        """Return the best cached answer above the similarity threshold, else None.

        Any Redis error degrades to a cache miss so the request still
        succeeds — but failures are counted, and a persistent failure
        streak raises one `error`-level alert so a silently broken cache
        (bad URL, wrong password, module flaking) is visible to operators
        instead of looking like ordinary misses.
        """
        async with trace_span(
            "cache.redis.lookup",
            run_type="retriever",
            inputs={
                "scope": scope,
                "embedding_dim": len(embedding),
                "threshold": self._settings.cache_similarity_threshold,
            },
            tags=["provider:redis", "component:semantic_cache"],
            settings=self._settings,
        ) as span:
            try:
                hit = await self._lookup_inner(embedding, scope=scope)
            except Exception as exc:
                self._lookup_failures += 1
                self._log.warning("cache_lookup_failed", error=f"{type(exc).__name__}: {exc}")
                if self._lookup_failures == _LOOKUP_FAILURE_ALERT_THRESHOLD:
                    self._log.error(
                        "cache_lookup_failing",
                        consecutive_failures=self._lookup_failures,
                        last_error=f"{type(exc).__name__}: {exc}",
                    )
                span.set_outputs(
                    {
                        "hit": False,
                        "error": f"{type(exc).__name__}: {exc}",
                        "consecutive_failures": self._lookup_failures,
                    }
                )
                return None
            self._lookup_failures = 0
            if hit is not None:
                span.set_outputs(
                    {
                        "hit": True,
                        "similarity": round(hit["similarity"], 4),
                        "cache_key": hit["cache_key"],
                    }
                )
            else:
                span.set_outputs({"hit": False})
            return hit

    async def _lookup_inner(self, embedding: list[float], *, scope: str) -> CacheHit | None:
        """Score the scope's entries and keep the best match above threshold."""
        query_vector = np.asarray(embedding, dtype=np.float32)
        query_norm = float(np.linalg.norm(query_vector))
        if query_norm == 0:  # a zero vector can't be scored
            return None

        hit = await self._knn_lookup(query_vector, query_norm, scope=scope)
        if hit is not None:
            return hit
        return await self._scan_lookup(embedding, query_norm, scope=scope)

    # ---- fast path: RediSearch KNN -------------------------------------------

    async def _knn_lookup(
        self,
        query_vector: NDArray[np.float32],
        query_norm: float,
        *,
        scope: str,
    ) -> CacheHit | None:
        """KNN lookup via RediSearch. None when unavailable or no match."""
        if not self._search_checked:
            # Entries from a previous process may exist with an index
            # already; probing here would need the stored dim, so only
            # report availability once a store created the index.
            return None
        if not self._search_ok:
            return None

        blob = query_vector.astype(np.float32).tobytes()
        # TAG-filter to one scope so lookups never cross tenant boundaries.
        # TAG query syntax escapes everything except word characters.
        escaped = re.sub(r"(\W)", r"\\\1", scope)
        try:
            from redis.commands.search.query import Query

            search_client = cast("Any", self._client.ft(self._index_name()))
            knn = Query(f"@scope:{{{escaped}}} =>[KNN 1 @emb $vec AS vector_score]").dialect(2)
            result = await search_client.search(knn, query_params={"vec": blob})
        except Exception as exc:
            # Dim mismatch, index dropped, module flaked — fall back safely.
            self._log.warning(
                "cache_knn_failed",
                error=f"{type(exc).__name__}: {exc}",
            )
            return None

        if not result.total or not result.docs:
            return None

        doc = result.docs[0]
        hgetall = cast("Any", self._client).hgetall
        raw = await hgetall(doc.id)
        entry = self._decode_hash(raw)
        if entry is None or len(entry["embedding"]) != len(query_vector):
            return None

        stored_vector = np.asarray(entry["embedding"], dtype=np.float32)
        stored_norm = float(np.linalg.norm(stored_vector))
        if stored_norm == 0 or query_norm == 0:
            return None

        similarity = float(np.dot(query_vector, stored_vector) / (query_norm * stored_norm))
        if similarity < self._settings.cache_similarity_threshold:
            return None

        self._log.info("cache_hit", scope=scope, similarity=round(similarity, 4), mode="knn")
        return CacheHit(answer=entry["answer"], similarity=similarity, cache_key=doc.id)

    # ---- fallback path: bounded scan -----------------------------------------

    async def _scan_lookup(
        self,
        embedding: list[float],
        query_norm: float,
        *,
        scope: str,
    ) -> CacheHit | None:
        """Bounded SCAN + in-process cosine scoring (module-free Redis)."""
        keys = await self._scan_keys(scope)
        if not keys:
            return None

        entries = await self._load_entries(keys)
        query_vector = np.asarray(embedding, dtype=np.float32)

        best_similarity = -1.0
        best: CacheHit | None = None
        for key, entry in zip(keys, entries, strict=True):
            if entry is None or len(entry["embedding"]) != len(embedding):
                continue

            stored_vector = np.asarray(entry["embedding"], dtype=np.float32)
            stored_norm = float(np.linalg.norm(stored_vector))
            if stored_norm == 0:
                continue

            similarity = float(np.dot(query_vector, stored_vector) / (query_norm * stored_norm))
            if similarity > best_similarity:
                best_similarity = similarity
                best = CacheHit(
                    answer=entry["answer"],
                    similarity=similarity,
                    cache_key=key.decode("utf-8", errors="replace"),
                )

        if best is None or best_similarity < self._settings.cache_similarity_threshold:
            return None

        self._log.info(
            "cache_hit",
            scope=scope,
            similarity=round(best_similarity, 4),
            mode="scan",
        )
        return best

    async def store(
        self,
        *,
        query: str,
        answer: str,
        embedding: list[float],
        scope: str = "default",
    ) -> None:
        """Cache one query/answer pair with the configured TTL.

        The new entry is written first (an atomic HASH+EXPIRE pipeline), so
        a crash between write and trim only leaves the scope one entry over
        cap — never a lost answer. Cap enforcement then runs under a short
        distributed lock: without it, concurrent workers all scan the scope
        before any of them trims, each sees room for "one more", and the
        cap is overshot by the number of racing workers.
        """
        payload = json.dumps(
            {"query": query, "answer": answer},
            separators=(",", ":"),
        )
        key = f"{self._key(scope)}:{uuid.uuid4().hex}"
        emb_blob = np.asarray(embedding, dtype=np.float32).tobytes()

        async with trace_span(
            "cache.redis.store",
            run_type="tool",
            inputs={
                "scope": scope,
                "query_length": len(query),
                "answer_length": len(answer),
                "ttl_seconds": self._settings.cache_ttl_seconds,
            },
            tags=["provider:redis", "component:semantic_cache"],
            settings=self._settings,
        ) as span:
            try:
                # redis-py's Pipeline stubs are a sync/async union — cast once
                # at this boundary and use the (real) async API below.
                pipeline = cast("Any", self._client.pipeline(transaction=True))
                async with pipeline as pipe:
                    pipe.hset(
                        key,
                        mapping={"payload": payload, "emb": emb_blob, "scope": scope},
                    )
                    pipe.expire(key, self._settings.cache_ttl_seconds)
                    await pipe.execute()
                await self._ensure_search_index(len(embedding))
                await self._enforce_scope_cap_locked(scope)
                span.set_outputs({"stored": True, "cache_key": key})
            except Exception as exc:
                self._log.warning("cache_store_failed", error=f"{type(exc).__name__}: {exc}")
                span.set_outputs({"stored": False, "error": f"{type(exc).__name__}: {exc}"})

    async def _enforce_scope_cap_locked(self, scope: str) -> None:
        """Run cap enforcement while holding the scope's eviction lock.

        Workers that cannot take the lock skip trimming: the holder's scan
        happens after their inserts were already written, so its trim sees
        their keys too. Overshoot is therefore bounded by in-flight stores
        at lock-acquisition time and self-corrects on the next store.
        """
        token = uuid.uuid4().hex
        lock_key = f"{self._key(scope)}:cap-lock"
        try:
            acquired = bool(
                await self._client.set(
                    lock_key,
                    token,
                    nx=True,
                    ex=_CAP_LOCK_TTL_SECONDS,
                )
            )
        except Exception as exc:
            # Locking is an optimization around eviction; a lock failure
            # must not fail the store that already wrote its entry.
            self._log.warning(
                "cache_cap_lock_failed",
                scope=scope,
                error=f"{type(exc).__name__}: {exc}",
            )
            return
        if not acquired:
            self._log.debug("cache_cap_deferred", scope=scope)
            return
        try:
            await self._enforce_scope_cap(scope)
        finally:
            # Release only if we still own the lock (a TTL-expired lock may
            # have been taken over by another worker). Best-effort: a failed
            # release costs nothing but the lock's own TTL.
            with suppress(Exception):
                await self._release_lock(lock_key, token)

    async def _enforce_scope_cap(self, scope: str) -> None:
        """Evict closest-to-expiry entries when a scope exceeds its cap."""
        keys = await self._scan_keys(scope, limit=None)
        # The lock key shares the scope prefix; it must never count as an
        # entry (or be evicted) during trimming.
        lock_key = f"{self._key(scope)}:cap-lock".encode()
        keys = [key for key in keys if key != lock_key]
        excess = len(keys) - self._settings.cache_max_entries_per_scope
        if excess <= 0:
            return

        # Lowest TTL expires first anyway — evict those, they'd vanish soonest.
        ttl_map: list[tuple[bytes, int]] = []
        for key in keys:
            ttl = await self._client.ttl(key)
            ttl_map.append((key, int(ttl)))
        ttl_map.sort(key=lambda item: item[1])

        evict = [key for key, _ in ttl_map[:excess]]
        if evict:
            await self._client.delete(*evict)
            self._log.info("cache_evicted", scope=scope, count=len(evict))

    async def clear(self, scope: str = "default") -> int:
        """Delete every entry in a scope. Returns the number removed."""
        try:
            keys = await self._scan_keys(scope, limit=None)
            if not keys:
                return 0
            removed = int(await self._client.delete(*keys))
            self._log.info("cache_cleared", scope=scope, count=removed)
            return removed
        except Exception as exc:
            self._log.warning("cache_clear_failed", error=f"{type(exc).__name__}: {exc}")
            return 0

    async def ping(self) -> bool:
        """Return True if Redis answers PING."""
        try:
            # The stubs type ping() as a sync/async union; the async client
            # always awaits. Narrow at this boundary.
            ping = cast("Any", self._client).ping
            pong = await ping()
            return bool(pong)
        except Exception as exc:
            self._log.warning("cache_ping_failed", error=f"{type(exc).__name__}: {exc}")
            return False

    # ---- decoding ------------------------------------------------------------

    def _decode_hash(self, raw: dict[bytes, bytes]) -> dict[str, Any] | None:
        """Parse one HASH entry (payload JSON + float32 embedding blob)."""
        if not raw:
            return None
        try:
            payload = json.loads(raw[b"payload"])
            emb_blob = raw[b"emb"]
        except (KeyError, json.JSONDecodeError, UnicodeDecodeError):
            return self._corrupt(None)
        if not isinstance(payload, dict):
            return self._corrupt(None)

        typed_payload = cast("dict[str, Any]", payload)
        answer = typed_payload.get("answer")
        if not isinstance(answer, str) or not emb_blob:
            return self._corrupt(None)

        embedding = np.frombuffer(emb_blob, dtype=np.float32).tolist()
        return {"answer": answer, "embedding": embedding}

    def _decode_legacy_string(self, raw: bytes | None, *, key: bytes) -> dict[str, Any] | None:
        """Parse one legacy STRING entry (single JSON blob with embedding)."""
        if raw is None:
            return None
        try:
            entry = json.loads(raw)
        except (json.JSONDecodeError, UnicodeDecodeError):
            return self._corrupt(key)

        if not isinstance(entry, dict):
            return self._corrupt(key)

        typed = cast("dict[str, Any]", entry)
        answer = typed.get("answer")
        embedding = typed.get("embedding")
        if isinstance(answer, str) and isinstance(embedding, list):
            return {"answer": answer, "embedding": embedding}
        return self._corrupt(key)

    def _corrupt(self, key: bytes | None) -> None:
        """Log a corrupt cache entry (when we know its key) and skip it."""
        if key is not None:
            self._log.warning("cache_entry_corrupt", key=key.decode("utf-8", errors="replace"))
        return None
