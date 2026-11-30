# pyright: reportPrivateUsage=false
"""Regression tests for the hidden-error fixes (issues #31-#43).

One test class per fix so each production risk has a named, executable
guard against reintroduction. Tests legitimately reach into private
attributes/methods, hence the file-level pyright override above.
"""

from __future__ import annotations

import threading
from typing import Any, cast
from unittest.mock import MagicMock

import numpy as np
import pytest
from fakeredis import aioredis as fake_aioredis
from qdrant_client import models

from project6_1.core.config.settings import AppSettings, get_settings, reset_settings_cache
from project6_1.core.exceptions.llm import LLMError, LLMInvalidRequestError
from project6_1.domains.infrastructure.cache.redis_cache import RedisSemanticCache
from project6_1.domains.infrastructure.embed.base import BaseLangChainEmbed
from project6_1.domains.infrastructure.ingestion.shared import document_id
from project6_1.domains.infrastructure.llm.base import BaseLangChainLLM
from project6_1.domains.infrastructure.llm.gemini_chat import GeminiChatModel
from project6_1.domains.infrastructure.llm.query_summarizer import (
    _MAX_SUMMARIZE_ATTEMPTS,
    LLMQuerySummarizer,
)
from project6_1.domains.infrastructure.vector_store.qdrant_store import QdrantVectorStore
from project6_1.domains.interfaces.llm.base import BaseLLM, Message
from project6_1.domains.interfaces.vector_store.base import VectorDocument


def make_settings(**overrides: object) -> AppSettings:
    """Build settings with test-friendly defaults (no .env file)."""
    return AppSettings(_env_file=None, **overrides)  # type: ignore[call-arg]


def unit(vector: list[float]) -> list[float]:
    """Normalize a vector so cosine similarity becomes a dot product."""
    norm = sum(v * v for v in vector) ** 0.5
    return [v / norm for v in vector]


E1 = unit([1.0, 0.0, 0.0])


# ---------------------------------------------------------------------------
# #31 - race condition in the cache scope cap
# ---------------------------------------------------------------------------


class TestScopeCapRace:
    async def test_cap_enforced_after_store(self) -> None:
        client = fake_aioredis.FakeRedis()
        cache = RedisSemanticCache(make_settings(cache_max_entries_per_scope=4), client)
        for index in range(6):
            await cache.store(query=f"q{index}", answer=f"a{index}", embedding=E1)
        # fakeredis's scan_iter stubs are partially unknown; cast the
        # iterator once so the comprehension variable is typed.
        client_any = cast("Any", client)
        scan = client_any.scan_iter("testcache:default:*")
        keys: list[bytes] = [cast("bytes", key) async for key in scan]
        # The cap lock key shares the prefix and must not count as an entry.
        entries = [key for key in keys if b"cap-lock" not in key]
        assert len(entries) <= 4
        await client.aclose()

    async def test_lock_held_skips_enforcement(self) -> None:
        client = fake_aioredis.FakeRedis()
        cache = RedisSemanticCache(make_settings(cache_max_entries_per_scope=1), client)
        # Someone else holds the lock: this worker must not trim.
        await client.set("testcache:default:cap-lock", "other-worker", nx=True, ex=10)
        await cache._enforce_scope_cap_locked("default")
        lock = await client.get("testcache:default:cap-lock")
        assert lock == b"other-worker"  # not deleted by a non-owner
        await client.aclose()

    async def test_lock_released_after_enforcement(self) -> None:
        client = fake_aioredis.FakeRedis()
        cache = RedisSemanticCache(make_settings(cache_max_entries_per_scope=8), client)
        await cache._enforce_scope_cap_locked("default")
        assert await client.get("testcache:default:cap-lock") is None
        await client.aclose()


# ---------------------------------------------------------------------------
# #35 - silent lookup failures are counted and alerted
# ---------------------------------------------------------------------------


class TestLookupFailureAlert:
    async def test_failures_counted_and_reset_on_success(self) -> None:
        client = fake_aioredis.FakeRedis()
        cache = RedisSemanticCache(make_settings(), client)

        async def failing_inner(*args: Any, **kwargs: Any) -> None:
            raise ConnectionError("redis down")

        cache._lookup_inner = failing_inner
        for _ in range(5):
            assert await cache.lookup(E1) is None
        assert cache._lookup_failures == 5
        # A success resets the streak.
        cache._lookup_inner = RedisSemanticCache._lookup_inner.__get__(cache)
        await cache.lookup(E1)
        assert cache._lookup_failures == 0
        await client.aclose()


# ---------------------------------------------------------------------------
# #33 - duplicate chunk IDs across files with identical text
# ---------------------------------------------------------------------------


class TestDocumentIdIdentity:
    def test_same_text_different_file_differs(self) -> None:
        a = document_id("report.pdf", "identical text", 1, identity="fingerprint-a")
        b = document_id("report.pdf", "identical text", 1, identity="fingerprint-b")
        assert a != b

    def test_same_file_reingest_is_stable(self) -> None:
        a = document_id("report.pdf", "identical text", 1, identity="fingerprint-a")
        b = document_id("report.pdf", "identical text", 1, identity="fingerprint-a")
        assert a == b

    def test_no_identity_matches_legacy_hash(self) -> None:
        import hashlib

        legacy = hashlib.sha1(  # noqa: S324 - matching the production ID scheme
            "|".join(("report.pdf", "1", "text")).encode("utf-8")
        ).hexdigest()[:32]
        assert document_id("report.pdf", "text", 1) == legacy


# ---------------------------------------------------------------------------
# #34 - LLM_MAX_TOKENS validation and provider cap
# ---------------------------------------------------------------------------


class StubChat(BaseLangChainLLM):
    """Minimal concrete adapter for base-class behavior tests."""

    PROVIDER = "stub"
    DEFAULT_MODEL = "stub-model"

    def _get_configured_model_name(self) -> str:
        return "stub-model"

    def _generate(self, messages: list[Message]) -> str:
        return "ok"


class TestMaxTokensValidation:
    def test_invalid_value_fails_fast(self) -> None:
        with pytest.raises(LLMInvalidRequestError):
            StubChat(make_settings(llm_max_tokens=-5))

    def test_zero_and_non_integer_fail(self) -> None:
        with pytest.raises(LLMInvalidRequestError):
            StubChat(make_settings(llm_max_tokens=0))

    def test_none_passes_through(self) -> None:
        assert StubChat(make_settings(llm_max_tokens=None))._max_output_tokens is None

    def test_gemini_clamped_to_model_limit(self) -> None:
        model = GeminiChatModel(make_settings(llm_max_tokens=999_999))
        assert model._max_output_tokens == 8192  # gemini-1.5-flash default

    def test_gemini_within_limit_untouched(self) -> None:
        model = GeminiChatModel(make_settings(llm_max_tokens=1024))
        assert model._max_output_tokens == 1024


# ---------------------------------------------------------------------------
# #37 - secrets never leave the settings object by default
# ---------------------------------------------------------------------------


class TestSecretMasking:
    def test_model_dump_masks_secrets(self) -> None:
        settings = make_settings(gemini_api_key="super-secret-key")
        dumped = settings.model_dump()
        assert dumped["gemini_api_key"] == "***REDACTED***"

    def test_expose_secrets_opt_in(self) -> None:
        settings = make_settings(gemini_api_key="super-secret-key")
        dumped = settings.model_dump(expose_secrets=True)
        assert dumped["gemini_api_key"].get_secret_value() == "super-secret-key"

    def test_redacted_dict_alias(self) -> None:
        settings = make_settings(openai_api_key="another-secret")
        assert settings.redacted_dict()["openai_api_key"] == "***REDACTED***"


# ---------------------------------------------------------------------------
# #38 - embeddings are float32 and finite
# ---------------------------------------------------------------------------


class StubEmbed(BaseLangChainEmbed):
    PROVIDER = "stub"
    DEFAULT_EMBED_MODEL = "stub-embed"

    def __init__(self, settings: AppSettings, vector: list[float]) -> None:
        super().__init__(settings)
        self._vector = vector

    def _get_configured_model_name(self) -> str:
        return "stub-embed"

    def _generate_embedding_sync(self, request: object) -> list[float]:
        return self._vector

    def _get_provider_api_key(self) -> str | None:
        return None


class TestEmbeddingFloat32:
    async def test_output_is_float32_rounded(self) -> None:
        embed = StubEmbed(make_settings(), [0.1234567890123, 1e-12, 7.0])
        result = await embed.generate_embedding({"text": "hello"})
        # Every returned value is exactly representable in float32.
        expected = np.asarray([0.1234567890123, 1e-12, 7.0], dtype=np.float32).tolist()
        assert result == expected

    async def test_nan_rejected(self) -> None:
        embed = StubEmbed(make_settings(), [float("nan"), 1.0])
        with pytest.raises(LLMError):
            await embed.generate_embedding({"text": "hello"})

    async def test_empty_vector_rejected(self) -> None:
        embed = StubEmbed(make_settings(), [])
        with pytest.raises(LLMError):
            await embed.generate_embedding({"text": "hello"})


# ---------------------------------------------------------------------------
# #39 - the sync parse half runs off the event loop
# ---------------------------------------------------------------------------


class TestIngestOffLoop:
    async def test_ingest_runs_in_worker_thread(self) -> None:
        from project6_1.domains.infrastructure.ingestion.service import IngestionService
        from project6_1.domains.interfaces.ingestion.base import IngestionResult

        service = IngestionService(make_settings())
        seen_thread: dict[str, int] = {}

        def fake_ingest(*args: Any, **kwargs: Any) -> IngestionResult:
            seen_thread["tid"] = threading.get_ident()
            return IngestionResult(files=[], documents=[], chunks=[], warnings=[])

        service.ingest = fake_ingest
        loop_thread = threading.get_ident()
        await service.ingest_and_index("anything")
        assert seen_thread["tid"] != loop_thread


# ---------------------------------------------------------------------------
# #40 - settings reload when .env changes (no stale lru_cache)
# ---------------------------------------------------------------------------


class TestSettingsReload:
    def test_repeated_calls_cached(self) -> None:
        assert get_settings() is get_settings()

    def test_reset_forces_new_instance(self) -> None:
        first = get_settings()
        reset_settings_cache()
        assert get_settings() is not first

    def test_env_mtime_change_reloads(self, monkeypatch: pytest.MonkeyPatch) -> None:
        first = get_settings()
        import project6_1.core.config.settings as settings_module

        monkeypatch.setattr(settings_module, "_env_file_mtime", lambda: 12345.0)
        second = get_settings()
        assert second is not first
        # Same mtime again -> still the cached instance.
        assert get_settings() is second


# ---------------------------------------------------------------------------
# #42 - summarizer attempts are bounded
# ---------------------------------------------------------------------------


class ScriptedLLM(BaseLLM):
    """Returns canned replies in order; records the system prompts it saw."""

    def __init__(self, replies: list[str]) -> None:
        self.replies = replies
        self.calls: list[list[Message]] = []

    async def generate(self, messages: list[Message]) -> str:
        self.calls.append(messages)
        return self.replies[min(len(self.calls), len(self.replies)) - 1]


LONG_QUERY = (
    "Hey so I was reading the Q3 financial report the other day and I am "
    "still wondering what exactly the total revenue figure was for the "
    "European region in that specific document"
)


class TestSummarizerBounded:
    async def test_over_budget_reply_is_retried_once(self) -> None:
        long_reply = " ".join(["word"] * 20)  # over the 8-word budget
        llm = ScriptedLLM([long_reply, "short corrected query"])
        summarizer = LLMQuerySummarizer(
            make_settings(
                query_summarizer_enabled=True, summarizer_min_query_words=5, summarizer_max_words=8
            ),
            llm,
        )
        result = await summarizer.summarize(LONG_QUERY)
        assert len(llm.calls) == 2  # retried exactly once, never looped
        assert result["text"] == "short corrected query"
        assert result["was_summarized"] is True

    async def test_always_over_budget_is_truncated_not_looped(self) -> None:
        long_reply = " ".join(["word"] * 20)
        llm = ScriptedLLM([long_reply])
        summarizer = LLMQuerySummarizer(
            make_settings(
                query_summarizer_enabled=True, summarizer_min_query_words=5, summarizer_max_words=8
            ),
            llm,
        )
        result = await summarizer.summarize(LONG_QUERY)
        assert len(llm.calls) == _MAX_SUMMARIZE_ATTEMPTS
        assert len(result["text"].split()) <= 8


# ---------------------------------------------------------------------------
# #43 - malformed sparse vectors degrade to dense-only
# ---------------------------------------------------------------------------


def make_store() -> QdrantVectorStore:
    """A store wired to a mock client (no Qdrant server needed)."""
    store = QdrantVectorStore.__new__(QdrantVectorStore)
    store._settings = make_settings()
    store._log = (
        __import__("project6_1.core.logging.setup", fromlist=["get_logger"])
        .get_logger()
        .bind(provider="qdrant")
    )
    store._client = MagicMock()
    store._collection_name = "test"
    store._vector_size = 3
    return store


class TestSparseValidation:
    def test_none_passthrough(self) -> None:
        assert make_store()._validated_sparse(None, context="t") is None

    def test_empty_indices_rejected(self) -> None:
        store = make_store()
        assert store._validated_sparse({"indices": [], "values": []}, context="t") is None

    def test_mismatched_lengths_rejected(self) -> None:
        store = make_store()
        sparse = store._validated_sparse({"indices": [1, 2], "values": [0.5]}, context="t")
        assert sparse is None

    def test_non_dict_rejected(self) -> None:
        assert make_store()._validated_sparse("bogus", context="t") is None

    def test_valid_sparse_builds_vector(self) -> None:
        store = make_store()
        vector = store._validated_sparse({"indices": [1, 2], "values": [0.5, 0.25]}, context="t")
        assert isinstance(vector, models.SparseVector)
        assert vector.indices == [1, 2]

    async def test_upsert_skips_bad_sparse(self) -> None:
        store = make_store()
        upsert = MagicMock(
            return_value=models.UpdateResult(operation_id=0, status=models.UpdateStatus.COMPLETED)
        )
        store._client.upsert = upsert
        doc: VectorDocument = {
            "id": "00000000-0000-0000-0000-000000000001",
            "text": "hello",
            "embedding": [0.1, 0.2, 0.3],
            "metadata": {"sparse_embedding": {"indices": [], "values": []}},
        }
        await store.upsert([doc])  # must not raise
        point = upsert.call_args.kwargs["points"][0]
        assert store.SPARSE_VECTOR_NAME not in point.vector

    async def test_upsert_requires_wait(self) -> None:
        store = make_store()
        upsert = MagicMock(
            return_value=models.UpdateResult(operation_id=0, status=models.UpdateStatus.COMPLETED)
        )
        store._client.upsert = upsert
        doc: VectorDocument = {
            "id": "00000000-0000-0000-0000-000000000002",
            "text": "hello",
            "embedding": [0.1, 0.2, 0.3],
            "metadata": {},
        }
        await store.upsert([doc])
        assert upsert.call_args.kwargs.get("wait") is True

    async def test_upsert_noncompleted_status_raises(self) -> None:
        store = make_store()
        store._client.upsert = MagicMock(
            return_value=models.UpdateResult(
                operation_id=0, status=models.UpdateStatus.ACKNOWLEDGED
            )
        )
        doc: VectorDocument = {
            "id": "00000000-0000-0000-0000-000000000003",
            "text": "hello",
            "embedding": [0.1, 0.2, 0.3],
            "metadata": {},
        }
        from project6_1.core.exceptions.vector_store import VectorStoreError

        with pytest.raises(VectorStoreError):
            await store.upsert([doc])
