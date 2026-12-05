"""Qdrant-backed vector store.

Supports dense similarity search and hybrid search (dense + sparse) via the
Query API. Requires qdrant-client >= 1.10 and a Qdrant server >= 1.10.
"""

from __future__ import annotations

from typing import Any, cast

from qdrant_client import QdrantClient, models

from ....core.config.settings import AppSettings
from ....core.exceptions.vector_store import (
    EmbeddingDimensionMismatchError,
    VectorStoreError,
)
from ....core.logging.setup import get_logger
from ....core.observability import trace_span
from ...interfaces.vector_store.base import (
    BaseVectorStore,
    SearchQuery,
    SearchResult,
    VectorDocument,
)
from .filter_builder import QdrantFilterBuilder


class QdrantVectorStore(BaseVectorStore):
    """Vector store backed by Qdrant. Owns collection setup, upserts and search."""

    PROVIDER = "qdrant"

    # Named sparse vector used for the sparse half of hybrid search.
    SPARSE_VECTOR_NAME = "text_sparse"

    # Points sent per upsert request. Very large batches blow past HTTP
    # request-size limits on hosted Qdrant; smaller batches also mean a
    # failed request discards less work when the caller retries.
    UPSERT_BATCH_SIZE = 100

    def __init__(self, settings: AppSettings) -> None:
        self._settings = settings
        self._log = get_logger().bind(provider=self.PROVIDER)
        self._filter_builder = QdrantFilterBuilder(settings)

        api_key: str | None = (
            settings.qdrant_api_key.get_secret_value() if settings.qdrant_api_key else None
        )

        # qdrant-client's own default timeout is only 5 seconds, which is
        # far too small for large upserts to a remote/cloud cluster — the
        # request dies with "ResponseHandlingException: The read operation
        # timed out". Use the configured (much larger) timeout instead.
        self._client = QdrantClient(
            url=settings.qdrant_url,
            api_key=api_key,
            timeout=settings.qdrant_timeout,
        )
        self._collection_name = settings.qdrant_collection_name
        self._vector_size = settings.qdrant_vector_size

        self._ensure_collection()
        self._validate_collection_dimension()

    def _validate_collection_dimension(self) -> None:
        """Compare the live collection's vector size with the configured one.

        A mismatch between the embedding provider's output and the Qdrant
        collection otherwise only surfaces at insert time (mid-pipeline);
        validating at startup turns it into an immediate, actionable
        configuration error instead.
        """
        try:
            info = self._client.get_collection(self._collection_name)
            vectors = info.config.params.vectors
            # Unnamed dense vector -> VectorParams; named vectors -> dict.
            if isinstance(vectors, models.VectorParams):
                live_size = int(vectors.size)
            else:  # pragma: no cover - only when named vectors are configured
                self._log.warning(
                    "collection_dimension_check_skipped",
                    collection=self._collection_name,
                    reason="named vector configuration",
                )
                return
        except Exception as error:
            # Introspection is best-effort: don't block startup on it.
            self._log.warning(
                "collection_dimension_check_failed",
                collection=self._collection_name,
                error=f"{type(error).__name__}: {error}",
            )
            return

        if live_size != self._vector_size:
            raise EmbeddingDimensionMismatchError(
                f"collection {self._collection_name!r} is configured for {live_size}-dimension "
                f"vectors but QDRANT_DIMENSION is {self._vector_size}. Fix: align "
                f"QDRANT_DIMENSION with the embedding provider's output size, or recreate "
                f"the collection at the new size."
            )

        self._warn_on_embed_model_mismatch()

    def _warn_on_embed_model_mismatch(self) -> None:
        """Warn loudly if stored points were indexed by a different embedder."""
        try:
            points, _ = self._client.scroll(
                collection_name=self._collection_name,
                limit=5,
                with_payload=True,
                with_vectors=False,
            )
        except Exception:
            return
        if not points:
            return

        active_provider = self._settings.embed_provider.value.lower()
        active_model_map = {
            "gemini": self._settings.gemini_embedding_model,
            "cohere": self._settings.cohere_embed_models,
            "vercel": self._settings.vercel_embedding_model,
            "openrouter": self._settings.openrouter_embedding_model,
        }
        active_model = active_model_map.get(active_provider, active_provider)
        for point in points:
            payload = point.payload or {}
            stored_provider = payload.get("embed_provider")
            stored_model = payload.get("embed_model")
            if (
                isinstance(stored_provider, str)
                and stored_provider.lower() != active_provider
            ) or (isinstance(stored_model, str) and stored_model != active_model):
                self._log.warning(
                    "embedding_model_mismatch_detected",
                    collection=self._collection_name,
                    stored_provider=stored_provider,
                    stored_model=stored_model,
                    active_provider=active_provider,
                    active_model=active_model,
                    hint="Re-index the collection with the active embedding model; "
                    "matching dimensions from different models are orthogonal.",
                )
                return

    def _ensure_collection(self) -> None:
        """Create the collection (one unnamed dense vector + one sparse vector) if missing."""
        if self._client.collection_exists(self._collection_name):
            return

        self._log.info(
            "creating_qdrant_collection",
            collection=self._collection_name,
            vector_size=self._vector_size,
        )
        self._client.create_collection(
            collection_name=self._collection_name,
            vectors_config=models.VectorParams(
                size=self._vector_size,
                distance=models.Distance.COSINE,
            ),
            sparse_vectors_config={
                self.SPARSE_VECTOR_NAME: models.SparseVectorParams(
                    index=models.SparseIndexParams(on_disk=False),
                ),
            },
        )
        self._create_payload_indexes()

    # Payload fields that are numeric, so they get an integer index (all
    # other allowlisted filter fields are keyword-indexed).
    _INTEGER_PAYLOAD_FIELDS = frozenset({"page", "chunk_index"})

    def _create_payload_indexes(self) -> None:
        """Index the allowlisted metadata filter fields at creation time.

        Indexed payload fields turn filtered searches from a full scan
        into an index lookup, so query-time filters stay fast. Indexing
        at collection setup (instead of at query time) also validates the
        allowlist once, when the collection is provisioned.
        """
        for field in sorted(self._settings.allowed_metadata_filter_fields):
            schema = (
                models.PayloadSchemaType.INTEGER
                if field in self._INTEGER_PAYLOAD_FIELDS
                else models.PayloadSchemaType.KEYWORD
            )
            try:
                self._client.create_payload_index(
                    collection_name=self._collection_name,
                    field_name=field,
                    field_schema=schema,
                )
            except Exception as error:
                # Indexing is an optimization: an old Qdrant server or a
                # pre-existing index must not block collection setup.
                self._log.warning(
                    "payload_index_skipped",
                    field=field,
                    error=f"{type(error).__name__}: {error}",
                )

        # Index the case-normalized source companion so case-insensitive
        # source filters are index lookups too.
        try:
            self._client.create_payload_index(
                collection_name=self._collection_name,
                field_name=QdrantFilterBuilder.NORMALIZED_SOURCE_FIELD,
                field_schema=models.PayloadSchemaType.KEYWORD,
            )
        except Exception as error:
            self._log.warning(
                "payload_index_skipped",
                field=QdrantFilterBuilder.NORMALIZED_SOURCE_FIELD,
                error=f"{type(error).__name__}: {error}",
            )

    async def upsert(self, documents: list[VectorDocument]) -> None:
        """Insert or overwrite documents.

        Optional hybrid search: pass metadata["sparse_embedding"] as
        {"indices": [...], "values": [...]}. It's stored as a named sparse
        vector, not in the payload.

        Every request is sent with ``wait=True`` so the server confirms the
        write before we report success: without it a dropped connection
        mid-batch can silently leave partial data behind (the client
        returns before the write is durable). Documents are also sent in
        bounded batches so one huge call cannot exceed request-size limits.
        """
        if not documents:
            return

        async with trace_span(
            "vector_store.qdrant.upsert",
            run_type="tool",
            inputs={"collection": self._collection_name, "document_count": len(documents)},
            tags=["provider:qdrant", "operation:upsert"],
            settings=self._settings,
        ) as span:
            points: list[models.PointStruct] = []
            for doc in documents:
                # Fail fast with a clear message instead of letting Qdrant reply
                # "400 Vector dimension error: expected dim: 1024, got 3072".
                if len(doc["embedding"]) != self._vector_size:
                    raise EmbeddingDimensionMismatchError(
                        f"embedding for document {doc['id']} has {len(doc['embedding'])} "
                        f"dimensions but collection {self._collection_name!r} expects "
                        f"{self._vector_size}. Fix: embed with output dimension "
                        f"{self._vector_size} (EMBED provider settings) or recreate the "
                        f"collection at the new size."
                    )
                metadata = doc["metadata"]

                # "" is the key Qdrant uses for the unnamed (default) dense vector.
                vector: dict[str, Any] = {"": doc["embedding"]}
                payload: dict[str, Any] = {
                    "text": doc["text"],
                    **{k: v for k, v in metadata.items() if k != "sparse_embedding"},
                }
                # Case-insensitive filter support: `source` (a filename) is
                # matched without case via this normalized companion field; the
                # original value stays untouched in the payload.
                source = payload.get("source")
                if isinstance(source, str) and source:
                    payload[QdrantFilterBuilder.NORMALIZED_SOURCE_FIELD] = source.lower()

                sparse = self._validated_sparse(
                    metadata.get("sparse_embedding"),
                    context=f"document {doc['id']}",
                )
                if sparse is not None:
                    vector[self.SPARSE_VECTOR_NAME] = sparse

                points.append(models.PointStruct(id=doc["id"], vector=vector, payload=payload))

            for start in range(0, len(points), self.UPSERT_BATCH_SIZE):
                batch = points[start : start + self.UPSERT_BATCH_SIZE]
                result = self._client.upsert(
                    collection_name=self._collection_name,
                    points=batch,
                    wait=True,
                )
                # With wait=True the server has applied the batch; still assert
                # the reported status so a non-committed response raises instead
                # of passing as success.
                status = getattr(result, "status", None)
                if status is not None and status != models.UpdateStatus.COMPLETED:
                    raise VectorStoreError(
                        f"Qdrant upsert batch ({len(batch)} points, offset {start}) "
                        f"returned non-completed status {status!r}; the batch was not "
                        f" durably written."
                    )
            span.set_outputs(
                {"upserted_count": len(documents), "collection": self._collection_name}
            )
            self._log.info(
                "upserted_documents",
                count=len(documents),
                collection=self._collection_name,
            )

    def _validated_sparse(self, sparse: Any, *, context: str) -> models.SparseVector | None:
        """Return a SparseVector for valid sparse data, else None with a warning.

        A provider that claims sparse support can still return an empty or
        malformed payload ({"indices": [], "values": []}, mismatched list
        lengths, non-list values). Passing those to Qdrant produces a cryptic
        server error (or a corrupt point); here they degrade to dense-only
        with a warning instead.
        """
        if sparse is None:
            return None
        if not isinstance(sparse, dict):
            self._log.warning(
                "sparse_embedding_invalid",
                context=context,
                reason=f"expected dict with 'indices'/'values', got {type(sparse).__name__}",
            )
            return None

        data = cast("dict[str, Any]", sparse)
        raw_indices = data.get("indices")
        raw_values = data.get("values")
        if not isinstance(raw_indices, list) or not isinstance(raw_values, list):
            self._log.warning(
                "sparse_embedding_invalid",
                context=context,
                reason=(
                    f"indices={type(cast('object', raw_indices)).__name__} "
                    f"values={type(cast('object', raw_values)).__name__} (lists expected); "
                    "skipping the sparse vector"
                ),
            )
            return None
        # Element types come from provider JSON, so they are validated as a
        # whole here rather than trusted blindly at every use site.
        indices = cast("list[int]", raw_indices)
        values = cast("list[float]", raw_values)
        if not indices or len(indices) != len(values):
            self._log.warning(
                "sparse_embedding_invalid",
                context=context,
                reason=(
                    f"indices[{len(indices)}] values[{len(values)}] "
                    "(empty or mismatched); skipping the sparse vector"
                ),
            )
            return None
        return models.SparseVector(indices=indices, values=values)

    async def search(self, query: SearchQuery) -> list[SearchResult]:
        """Return the best matches for a query embedding.

        Pass query["sparse_query_embedding"] as {"indices": [...], "values": [...]}
        to run hybrid search. Fused scores are RRF ranks, not cosine similarity.
        """
        search_filter = self._build_filter(query.get("filter"))
        sparse_query = self._validated_sparse(
            query.get("sparse_query_embedding"),
            context="query",
        )
        hybrid = sparse_query is not None

        async with trace_span(
            "retriever.qdrant",
            run_type="retriever",
            inputs={
                "collection": self._collection_name,
                "top_k": query["top_k"],
                "filter": query.get("filter"),
                "hybrid_search": hybrid,
                "embedding_dim": len(query["query_embedding"]),
            },
            tags=["provider:qdrant", "hybrid" if hybrid else "dense"],
            metadata={
                "collection": self._collection_name,
                "top_k": query["top_k"],
                "hybrid_search": hybrid,
            },
            settings=self._settings,
        ) as span:
            if sparse_query is not None:
                # Hybrid: fetch candidates from both vectors, then fuse ranks.
                # Filters must be applied inside each prefetch leg.
                response = self._client.query_points(
                    collection_name=self._collection_name,
                    prefetch=[
                        # Omitting "using" targets the unnamed dense vector.
                        models.Prefetch(
                            query=query["query_embedding"],
                            limit=query["top_k"],
                            filter=search_filter,
                        ),
                        models.Prefetch(
                            # sparse_query is already a validated SparseVector.
                            query=sparse_query,
                            using=self.SPARSE_VECTOR_NAME,
                            limit=query["top_k"],
                            filter=search_filter,
                        ),
                    ],
                    query=models.FusionQuery(fusion=models.Fusion.RRF),
                    limit=query["top_k"],
                    with_payload=True,
                )
            else:
                response = self._client.query_points(
                    collection_name=self._collection_name,
                    query=query["query_embedding"],
                    limit=query["top_k"],
                    query_filter=search_filter,
                    with_payload=True,
                )

            search_results: list[SearchResult] = []
            for point in response.points:
                payload = point.payload or {}
                search_results.append(
                    SearchResult(
                        id=str(point.id),
                        score=float(point.score),
                        text=str(payload.get("text") or ""),
                        # Underscore-prefixed fields are internal (e.g. the
                        # case-normalized source) and never shown to callers.
                        metadata={
                            k: v
                            for k, v in payload.items()
                            if k != "text" and not k.startswith("_")
                        },
                    )
                )

            span.record_documents(search_results)
            self._log.info(
                "vector_search",
                results_count=len(search_results),
                collection=self._collection_name,
            )
            return search_results

    def _build_filter(self, raw: dict[str, Any] | None) -> models.Filter | None:
        """Convert caller filter conditions into a Qdrant filter.

        Accepts the shorthand form (``{"source": "report.pdf"}``) and the
        operator form (``{"page": {"op": "gte", "value": 3}}``). Fields not
        on the settings allowlist are rejected with an error.
        """
        return self._filter_builder.build(raw)

    async def delete(self, ids: list[str]) -> None:
        """Remove documents by ID."""
        async with trace_span(
            "vector_store.qdrant.delete",
            run_type="tool",
            inputs={"collection": self._collection_name, "id_count": len(ids)},
            tags=["provider:qdrant", "operation:delete"],
            settings=self._settings,
        ) as span:
            self._client.delete(
                collection_name=self._collection_name,
                points_selector=models.PointIdsList(
                    points=cast("list[models.ExtendedPointId]", ids),
                ),
            )
            span.set_outputs({"deleted_count": len(ids)})
            self._log.info(
                "deleted_documents",
                count=len(ids),
                collection=self._collection_name,
            )
