"""Ingestion orchestrator: upload -> load -> split (-> embed -> index).

``ingest`` is the deterministic local pipeline: it stages files, parses
them into documents and splits those into chunks. ``ingest_and_index``
extends it with the remote half — chunk embeddings via the configured
embed provider and an upsert into the configured vector store — so a
single call takes a file from raw upload to searchable.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from ....core.config.settings import AppSettings, get_settings
from ....core.exceptions.ingestion import IndexingError
from ....core.logging.setup import get_logger
from ....core.observability import trace_span
from ...interfaces.embed.base import BaseEmbed
from ...interfaces.ingestion.base import (
    BaseLoader,
    BaseSplitter,
    Chunk,
    Document,
    IngestionResult,
    SourceFile,
)
from ...interfaces.vector_store.base import BaseVectorStore, VectorDocument
from .factory import build_loader, build_splitter
from .shared import point_id_from
from .upload import stage_upload


class IngestionService:
    """Facade over the ingestion pipeline; embed/index parts are optional."""

    def __init__(
        self,
        settings: AppSettings | None = None,
        *,
        embed: BaseEmbed | None = None,
        vector_store: BaseVectorStore | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._embed = embed
        self._vector_store = vector_store
        self._log = get_logger().bind(service="ingestion")

    # ---- pipeline stages -----------------------------------------------------

    def upload(
        self,
        source: str | Path | bytes,
        *,
        filename: str | None = None,
    ) -> list[SourceFile]:
        """Stage files for ingestion; see :func:`stage_upload` for inputs."""
        return stage_upload(source, filename=filename, settings=self._settings)

    def load(self, files: list[SourceFile]) -> list[Document]:
        """Parse staged files into documents using the type-matched loader."""
        documents: list[Document] = []
        for file in files:
            loader = self._loader_for(file)
            documents.extend(loader.load(file))
        self._log.info("load_stage_done", files=len(files), documents=len(documents))
        return documents

    def split(self, documents: list[Document]) -> list[Chunk]:
        """Turn documents into retrieval-ready chunks."""
        chunks = self._splitter().split(documents)
        self._log.info("split_stage_done", documents=len(documents), chunks=len(chunks))
        return chunks

    def ingest(
        self,
        source: str | Path | bytes,
        *,
        filename: str | None = None,
    ) -> IngestionResult:
        """Run upload -> load -> split and return everything produced."""
        source_label = filename or (
            f"<bytes:{len(source)}>" if isinstance(source, bytes) else str(source)
        )
        with trace_span(
            "ingestion.ingest",
            run_type="chain",
            inputs={"source": source_label},
            tags=["pipeline:ingestion"],
            settings=self._settings,
        ) as span:
            with trace_span(
                "ingestion.upload",
                run_type="tool",
                inputs={"source": source_label},
                settings=self._settings,
            ) as upload_span:
                files = self.upload(source, filename=filename)
                upload_span.set_outputs({"staged_files": len(files)})
            with trace_span(
                "ingestion.load",
                run_type="tool",
                inputs={"files": len(files)},
                settings=self._settings,
            ) as load_span:
                documents = self.load(files)
                load_span.set_outputs({"documents": len(documents)})
            with trace_span(
                "ingestion.split",
                run_type="tool",
                inputs={"documents": len(documents)},
                settings=self._settings,
            ) as split_span:
                chunks = self.split(documents)
                split_span.set_outputs({"chunks": len(chunks)})
            self._log.info(
                "ingestion_complete",
                files=len(files),
                documents=len(documents),
                chunks=len(chunks),
            )
            span.set_outputs(
                {"files": len(files), "documents": len(documents), "chunks": len(chunks)}
            )
            return IngestionResult(files=files, documents=documents, chunks=chunks, warnings=[])

    # ---- indexing ------------------------------------------------------------

    async def ingest_and_index(
        self,
        source: str | Path | bytes,
        *,
        filename: str | None = None,
    ) -> IngestionResult:
        """Run the full pipeline and index the chunks into the vector store.

        Chunk IDs are converted to dashed UUIDs (Qdrant point IDs must be
        UUIDs or integers); metadata stays in the payload unchanged.

        Indexing is batch-transactional: if any batch fails, the batches
        already upserted are deleted (best effort) so the vector store is
        never left with a partial document.

        The parse half (``ingest``: staging + PyMuPDF/python-docx parsing
        + splitting) is CPU- and I/O-bound synchronous work; it runs in a
        worker thread so a 100MB PDF cannot freeze the event loop and
        stall every other in-flight request while it parses.
        """
        source_label = filename or (
            f"<bytes:{len(source)}>" if isinstance(source, bytes) else str(source)
        )
        async with trace_span(
            "ingestion.ingest_and_index",
            run_type="chain",
            inputs={"source": source_label, "batch_size": self._settings.ingest_batch_size},
            tags=["pipeline:ingestion", "stage:index"],
            settings=self._settings,
        ) as span:
            result = await asyncio.to_thread(self.ingest, source, filename=filename)
            if not result["chunks"]:
                self._log.warning("index_skipped", reason="no chunks produced")
                span.set_outputs({"chunks": 0, "indexed": 0})
                return result

            vector_store = self._vector_store or self._build_vector_store()
            embed = self._embed or self._build_embed()

            batch_size = self._settings.ingest_batch_size
            total = len(result["chunks"])
            upserted_ids: list[str] = []
            try:
                for start in range(0, total, batch_size):
                    batch = result["chunks"][start : start + batch_size]
                    vector_documents = [await self._embed_chunk(embed, chunk) for chunk in batch]
                    await vector_store.upsert(vector_documents)
                    upserted_ids.extend(doc["id"] for doc in vector_documents)
                    self._log.info(
                        "index_batch_upserted",
                        upserted=len(batch),
                        total=total,
                    )
            except Exception as exc:
                span.record_state_transition(
                    "rollback",
                    before={"upserted_count": len(upserted_ids)},
                    after={"rolled_back": True},
                    note=f"{type(exc).__name__}: {exc}",
                )
                await self._rollback_index(vector_store, upserted_ids, cause=exc)
                raise IndexingError(
                    f"indexing failed after upserting {len(upserted_ids)} chunks; "
                    f"the affected points were rolled back: {exc}"
                ) from exc

            span.set_outputs({"chunks": total, "indexed": len(upserted_ids)})
            return result

    async def _rollback_index(
        self,
        vector_store: BaseVectorStore,
        upserted_ids: list[str],
        *,
        cause: Exception,
    ) -> None:
        """Best-effort removal of already-upserted points after a failure."""
        if not upserted_ids:
            return
        try:
            await vector_store.delete(upserted_ids)
            self._log.warning(
                "index_rolled_back",
                removed=len(upserted_ids),
                error=f"{type(cause).__name__}: {cause}",
            )
        except Exception as rollback_error:
            # Don't mask the original failure; surface the rollback one too.
            self._log.error(
                "index_rollback_failed",
                attempted=len(upserted_ids),
                error=f"{type(rollback_error).__name__}: {rollback_error}",
            )

    async def _embed_chunk(self, embed: BaseEmbed, chunk: Chunk) -> VectorDocument:
        """Embed one chunk and shape it as a vector-store document."""
        embedding = await embed.generate_embedding(
            {"text": chunk["text"], "task_type": "retrieval_document"}
        )
        metadata = {
            **chunk["metadata"],
            "embed_provider": self._settings.embed_provider.value,
            "embed_model": self._active_embed_model_name(),
        }
        return VectorDocument(
            id=point_id_from(chunk["id"]),
            text=chunk["text"],
            embedding=embedding,
            metadata=metadata,
        )

    def _active_embed_model_name(self) -> str:
        """Return the configured embedding model name for provenance metadata."""
        provider = self._settings.embed_provider.value.lower()
        if provider == "gemini":
            return self._settings.gemini_embedding_model
        if provider == "cohere":
            return self._settings.cohere_embed_models
        if provider == "vercel":
            return self._settings.vercel_embedding_model
        if provider == "openrouter":
            return self._settings.openrouter_embedding_model
        return provider

    def _build_embed(self) -> BaseEmbed:
        # Imported lazily: provider adapters pull heavy SDKs; the pure
        # load/split pipeline must not require any API keys.
        from ..embed.factory import build_embed

        return build_embed(self._settings)

    def _build_vector_store(self) -> BaseVectorStore:
        from ..vector_store.factory import build_vector_store

        return build_vector_store(self._settings)

    # ---- adapters ------------------------------------------------------------

    def _loader_for(self, file: SourceFile) -> BaseLoader:
        """Build the loader registered for this file's type."""
        return build_loader(file["file_type"], self._settings)

    def _splitter(self) -> BaseSplitter:
        """Build the configured chunk splitter."""
        return build_splitter(self._settings)
