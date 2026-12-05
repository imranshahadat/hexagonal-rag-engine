"""Embedding cache layer: skip re-embedding text we have already seen.

The same text is embedded twice in common RAG flows — once when a chunk
is indexed and again when the identical string comes back as a query —
so an in-process LRU in front of the provider cuts both latency and
provider cost. The cache is keyed by the SHA-256 of the text, bounded
by ``EMBED_CACHE_SIZE`` entries, and safe under concurrent async use.
"""

from __future__ import annotations

import asyncio
import hashlib
from collections import OrderedDict

from ....core.logging.setup import get_logger
from ....core.observability import trace_span
from ...interfaces.embed.base import BaseEmbed, EmbedRequest


class CachedEmbed(BaseEmbed):
    """LRU-decorated embedding provider with async-safe access."""

    PROVIDER = "cached"

    def __init__(self, inner: BaseEmbed, *, max_entries: int = 512) -> None:
        self._inner = inner
        self._max_entries = max(1, max_entries)
        self._cache: OrderedDict[str, list[float]] = OrderedDict()
        self._lock = asyncio.Lock()
        self._hits = 0
        self._misses = 0
        # BaseEmbed implementations aren't required to define PROVIDER.
        provider = getattr(inner, "PROVIDER", "unknown")
        self._log = get_logger().bind(component="embed_cache", provider=str(provider))

    @property
    def inner_provider(self) -> str:
        """Name of the wrapped provider (useful for logs and health checks)."""
        return str(getattr(self._inner, "PROVIDER", "unknown"))

    @staticmethod
    def _key(text: str, task_type: str | None = None) -> str:
        """Cache key: sha256 of task_type + exact text (embedding is task- and text-sensitive)."""
        raw = f"{task_type or ''}\0{text}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    async def generate_embedding(self, request: EmbedRequest) -> list[float]:
        """Return the cached vector for this text, or embed it once."""
        key = self._key(request["text"], request.get("task_type"))

        async with trace_span(
            "embed.lru_cache",
            run_type="chain",
            inputs={"text_length": len(request["text"]), "inner_provider": self.inner_provider},
            tags=["component:embed_cache", f"provider:{self.inner_provider}"],
        ) as span:
            async with self._lock:
                cached = self._cache.get(key)
                if cached is not None:
                    self._cache.move_to_end(key)
                    self._hits += 1
                    self._log.debug("embed_cache_hit", hits=self._hits, misses=self._misses)
                    span.set_outputs(
                        {"cache_hit": True, "dimensions": len(cached), "stats": self.stats()}
                    )
                    return cached

            embedding = await self._inner.generate_embedding(request)

            async with self._lock:
                self._cache[key] = embedding
                self._cache.move_to_end(key)
                self._misses += 1
                while len(self._cache) > self._max_entries:
                    self._cache.popitem(last=False)  # evict least-recently-used

            span.set_outputs(
                {"cache_hit": False, "dimensions": len(embedding), "stats": self.stats()}
            )
            return embedding

    def stats(self) -> dict[str, int]:
        """Return hit/miss counters — handy for tests and dashboards."""
        return {
            "hits": self._hits,
            "misses": self._misses,
            "entries": len(self._cache),
            "max_entries": self._max_entries,
        }
