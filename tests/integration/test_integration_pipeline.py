"""Integration tests: full Upload -> Index -> Search pipeline.

These exercise the real IngestionService wiring (staging, loading,
splitting, ID conversion, batching) against lightweight fakes for the
embed provider and vector store, so they run offline and fast.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest

from project6_1.core.config.settings import AppSettings
from project6_1.core.exceptions.ingestion import IndexingError
from project6_1.domains.infrastructure.ingestion.service import IngestionService
from project6_1.domains.interfaces.embed.base import BaseEmbed, EmbedRequest
from project6_1.domains.interfaces.vector_store.base import (
    BaseVectorStore,
    SearchQuery,
    SearchResult,
    VectorDocument,
)


class HashEmbed(BaseEmbed):
    """Deterministic fake embedding: vector shape depends on the text."""

    def __init__(self, dim: int = 8) -> None:
        self.dim = dim
        self.calls: list[str] = []

    async def generate_embedding(self, request: EmbedRequest) -> list[float]:
        self.calls.append(request["text"])
        seed = sum(ord(ch) for ch in request["text"])
        return [((seed >> i) & 1) * 1.0 + 0.1 for i in range(self.dim)]


class MemoryVectorStore(BaseVectorStore):
    """Minimal in-memory vector store with upsert/search/delete."""

    def __init__(self) -> None:
        self.points: dict[str, VectorDocument] = {}
        self.upsert_calls: list[list[VectorDocument]] = []
        self.deleted_ids: list[list[str]] = []
        self.fail_next_upsert_on_batch: int | None = None

    async def upsert(self, documents: list[VectorDocument]) -> None:
        if (
            self.fail_next_upsert_on_batch is not None
            and len(self.upsert_calls) == self.fail_next_upsert_on_batch
        ):
            self.fail_next_upsert_on_batch = None
            raise RuntimeError("simulated qdrant outage")
        self.upsert_calls.append(list(documents))
        for doc in documents:
            self.points[doc["id"]] = doc

    async def search(self, query: SearchQuery) -> list[SearchResult]:
        # Real cosine scoring so the pipeline's search half is meaningful.
        import numpy as np

        qv = np.asarray(query["query_embedding"], dtype=np.float32)
        scored: list[tuple[float, VectorDocument]] = []
        for doc in self.points.values():
            dv = np.asarray(doc["embedding"], dtype=np.float32)
            denom = float(np.linalg.norm(qv) * np.linalg.norm(dv))
            score = float(np.dot(qv, dv) / denom) if denom else 0.0
            scored.append((score, doc))
        scored.sort(key=lambda item: -item[0])
        return [
            SearchResult(
                id=doc["id"],
                score=score,
                text=doc["text"],
                metadata=doc["metadata"],
            )
            for score, doc in scored[: query["top_k"]]
        ]

    async def delete(self, ids: list[str]) -> None:
        self.deleted_ids.append(list(ids))
        for point_id in ids:
            self.points.pop(point_id, None)


@pytest.fixture()
def settings(tmp_path: Path) -> Iterator[AppSettings]:
    # Small chunk size (splitter clamps to >= 50) so multi-paragraph
    # documents really split into many chunks.
    # .env reading is disabled globally in tests/conftest.py.
    yield AppSettings(
        ingest_upload_dir=str(tmp_path / "uploads"),
        ingest_chunk_size=50,
        ingest_chunk_overlap=0,
    )


def make_service(settings: AppSettings) -> tuple[IngestionService, HashEmbed, MemoryVectorStore]:
    embed = HashEmbed()
    store = MemoryVectorStore()
    service = IngestionService(settings, embed=embed, vector_store=store)
    return service, embed, store


def paragraph(i: int) -> str:
    """One ~80-char paragraph the splitter will not merge with its neighbours."""
    return f"Chapter {i} covers the buffer preparation protocol used in lab {i} this week."


# ---- happy path --------------------------------------------------------------


async def test_upload_index_search_end_to_end(settings: AppSettings) -> None:
    service, embed, store = make_service(settings)
    document = "\n\n".join(paragraph(i) for i in range(8))

    result = await service.ingest_and_index(document.encode(), filename="protocol.txt")

    # Upload: file staged inside the configured upload dir.
    assert len(result["files"]) == 1
    staged = Path(result["files"][0]["path"])
    assert staged.parent == Path(settings.ingest_upload_dir)
    assert staged.exists()

    # Index: every chunk embedded exactly once and upserted.
    assert len(result["chunks"]) > 1, "document should split into several chunks"
    assert len(store.points) == len(result["chunks"])
    assert len(embed.calls) == len(result["chunks"])
    for point_id in store.points:
        uuid.UUID(point_id)  # Qdrant requires UUID-shaped point IDs
    for batch in store.upsert_calls:
        assert batch  # batches are never empty

    # Search: re-embedding a chunk's text retrieves exactly that chunk.
    target = result["chunks"][2]
    hits = await store.search(
        SearchQuery(
            query_embedding=await embed.generate_embedding({"text": target["text"]}),
            top_k=3,
            filter=None,
        )
    )
    assert hits
    assert hits[0]["text"] == target["text"]
    assert hits[0]["metadata"]["source"] == "protocol.txt"


async def test_ingest_batch_size_settings_are_honored(settings: AppSettings) -> None:
    settings.ingest_batch_size = 2
    service, _embed, store = make_service(settings)
    document = "\n\n".join(paragraph(i) for i in range(10))

    result = await service.ingest_and_index(document.encode(), filename="batched.txt")

    chunks = len(result["chunks"])
    assert chunks >= 5
    assert len(store.upsert_calls) == -(-chunks // 2)  # ceil(chunks / batch)
    assert all(len(batch) <= 2 for batch in store.upsert_calls)
    assert sum(len(batch) for batch in store.upsert_calls) == chunks


# ---- failure paths -----------------------------------------------------------


async def test_index_failure_rolls_back_upserted_batches(settings: AppSettings) -> None:
    store = MemoryVectorStore()
    service = IngestionService(settings, embed=HashEmbed(), vector_store=store)
    store.fail_next_upsert_on_batch = 1  # second batch upsert fails
    settings.ingest_batch_size = 2
    document = "\n\n".join(paragraph(i) for i in range(10))

    with pytest.raises(IndexingError):
        await service.ingest_and_index(document.encode(), filename="rollback.txt")

    # The first (successful) batch was deleted; nothing remains indexed.
    assert len(store.deleted_ids) == 1
    first_batch_ids = [doc["id"] for doc in store.upsert_calls[0]]
    assert store.deleted_ids[0] == first_batch_ids
    assert store.points == {}


async def test_rollback_failure_does_not_mask_original_error(settings: AppSettings) -> None:
    class BrokenDeleteStore(MemoryVectorStore):
        async def delete(self, ids: list[str]) -> None:
            raise RuntimeError("delete endpoint down")

    store = BrokenDeleteStore()
    service = IngestionService(settings, embed=HashEmbed(), vector_store=store)
    store.fail_next_upsert_on_batch = 1
    settings.ingest_batch_size = 2
    document = "\n\n".join(paragraph(i) for i in range(10))

    with pytest.raises(IndexingError, match="simulated qdrant outage"):
        await service.ingest_and_index(document.encode(), filename="double.txt")


# ---- metadata consistency ----------------------------------------------------


async def test_chunk_metadata_flows_into_search_results(settings: AppSettings) -> None:
    service, _embed, store = make_service(settings)

    await service.ingest_and_index(b"Single paragraph about refund policy.", filename="policy.md")

    assert store.points
    doc = next(iter(store.points.values()))
    assert doc["metadata"]["source"] == "policy.md"
    assert doc["metadata"]["file_type"] == "md"
    assert "parent_document_id" in doc["metadata"]
