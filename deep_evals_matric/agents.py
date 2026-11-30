"""RAG agent protocol and the real pipeline adapter.

``PipelineRagAgent`` is the agent under test. It runs the production RAG
flow end to end — embed the question, retrieve real chunks from the
configured vector store (Qdrant), generate the answer with the configured
LLM — using the exact components the application itself uses. This package
contains no stub or mock agent: every evaluation measures the real
pipeline and the real data stored in the vector store.

The application's concrete classes enter through the structural protocols
below (``SupportsEmbedding``, ``SupportsVectorSearch``, ``SupportsChat``),
so the harness can wire the real pipeline without importing the
application package at type-check time.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from typing import Any, Final, Protocol, TypedDict

from .types import AgentResponse, ChunkMetadata

logger = logging.getLogger(__name__)


class RagAgentProtocol(Protocol):
    """Anything that can answer questions and describe itself.

    ``skip_generation`` lets retrieval-only evaluations skip the LLM call:
    the agent still embeds the question and retrieves real chunks, but does
    not spend time or tokens generating an answer that will not be scored.
    """

    async def ask(self, question: str, *, skip_generation: bool = False) -> AgentResponse: ...

    def describe(self) -> dict[str, object]: ...


class EmbedTextRequest(TypedDict):
    """Embedding request payload (mirrors the application's ``EmbedRequest``)."""

    text: str


class VectorSearchRequest(TypedDict):
    """Vector search parameters (mirrors the application's ``SearchQuery``)."""

    query_embedding: list[float]
    top_k: int
    filter: dict[str, Any] | None


class RetrievedChunk(TypedDict):
    """One retrieved chunk (mirrors the application's ``SearchResult``)."""

    id: str
    score: float
    text: str
    metadata: dict[str, Any]


class ChatMessage(TypedDict):
    """One chat message (mirrors the application's ``Message``)."""

    role: str
    content: str


class SupportsEmbedding(Protocol):
    """Structural view of the application's embedding provider."""

    async def generate_embedding(self, request: EmbedTextRequest) -> Sequence[float]: ...


class SupportsVectorSearch(Protocol):
    """Structural view of the application's vector store."""

    async def search(self, query: VectorSearchRequest) -> list[RetrievedChunk]: ...


class SupportsChat(Protocol):
    """Structural view of the application's chat LLM."""

    async def generate(self, messages: list[ChatMessage]) -> str: ...


#: Grounded-answer system prompt. The assistant may only use the retrieved
#: context, which is what the correctness/faithfulness metrics assume.
DEFAULT_SYSTEM_PROMPT: Final[str] = (
    "You are a precise retrieval-augmented assistant. Answer the user's "
    "question using ONLY the context documents provided in the message. "
    "If the context does not contain the answer, reply that the provided "
    "documents do not contain the answer. Do not use outside knowledge and "
    "do not invent facts, numbers or sources."
)


class PipelineRagAgent:
    """Real RAG agent: embed -> vector-store search -> LLM generation.

    Every :meth:`ask` call exercises the actual production path: the
    question is embedded with the configured embedding provider, real
    chunks are retrieved from the configured vector store (the documents
    ingested into Qdrant), and the configured chat LLM writes the answer
    grounded in those chunks. Latency and per-stage timings are measured
    for the latency metric.

    A failure in any stage (embedding, search, generation) is contained:
    ``ask`` records the error on the response and lets the evaluation
    continue instead of aborting the whole run.
    """

    def __init__(
        self,
        embedder: SupportsEmbedding,
        store: SupportsVectorSearch,
        llm: SupportsChat,
        *,
        top_k: int = 4,
        mode: str = "dataset",
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    ) -> None:
        self.top_k = max(1, top_k)
        self.mode = mode
        self.system_prompt = system_prompt
        self._embedder = embedder
        self._store = store
        self._llm = llm

    async def ask(self, question: str, *, skip_generation: bool = False) -> AgentResponse:
        """Run the real pipeline for one question."""
        start = time.perf_counter()
        embedding_ms = 0.0
        retrieval_ms = 0.0
        generation_ms = 0.0
        context: list[str] = []
        metadata: list[ChunkMetadata] = []

        try:
            embed_started = time.perf_counter()
            embedding = list(await self._embedder.generate_embedding({"text": question}))
            embedding_ms = (time.perf_counter() - embed_started) * 1000

            search_started = time.perf_counter()
            hits = await self._store.search(
                {"query_embedding": embedding, "top_k": self.top_k, "filter": None}
            )
            retrieval_ms = (time.perf_counter() - search_started) * 1000

            context = [hit["text"] for hit in hits]
            metadata = [_chunk_metadata(hit) for hit in hits]

            if not skip_generation:
                generate_started = time.perf_counter()
                answer = await self._llm.generate(self._build_messages(question, context))
                generation_ms = (time.perf_counter() - generate_started) * 1000
            else:
                answer = ""
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - start) * 1000
            logger.exception("Agent pipeline failed for question %r", question)
            return AgentResponse(
                input_query=question,
                actual_answer="",
                context=context,
                context_metadata=metadata,
                latency_ms=elapsed_ms,
                latency_breakdown={
                    "embedding_ms": round(embedding_ms, 3),
                    "retrieval_ms": round(retrieval_ms, 3),
                    "generation_ms": round(generation_ms, 3),
                },
                error=str(exc),
            )

        return AgentResponse(
            input_query=question,
            actual_answer=answer,
            context=context,
            context_metadata=metadata,
            latency_ms=(time.perf_counter() - start) * 1000,
            latency_breakdown={
                "embedding_ms": round(embedding_ms, 3),
                "retrieval_ms": round(retrieval_ms, 3),
                "generation_ms": round(generation_ms, 3),
            },
        )

    def describe(self) -> dict[str, object]:
        """Identity of the real components wired into the pipeline."""
        return {
            "agent": "PipelineRagAgent",
            "mode": self.mode,
            "top_k": self.top_k,
            "embedder": type(self._embedder).__name__,
            "vector_store": type(self._store).__name__,
            "llm": type(self._llm).__name__,
        }

    def _build_messages(self, question: str, context: list[str]) -> list[ChatMessage]:
        """Compose the grounded prompt: system rules + context + question."""
        if context:
            block = "\n\n".join(
                f"[{index}] {text}" for index, text in enumerate(context, start=1)
            )
            user_content = f"Context documents:\n\n{block}\n\nQuestion: {question}"
        else:
            user_content = f"Context documents: (none retrieved)\n\nQuestion: {question}"
        return [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_content},
        ]


def _chunk_metadata(hit: RetrievedChunk) -> ChunkMetadata:
    """Map a retrieved chunk to the harness metadata, ignoring bad values."""
    meta: dict[str, Any] = hit.get("metadata", {})
    source = meta.get("source")
    page = meta.get("page")
    kind = meta.get("kind")
    return ChunkMetadata(
        id=hit.get("id"),
        score=hit.get("score"),
        source=source if isinstance(source, str) else None,
        page=page if isinstance(page, int) and not isinstance(page, bool) else None,
        kind=kind if isinstance(kind, str) else None,
    )
