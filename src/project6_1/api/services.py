"""Application services and lazy DI container backing the FastAPI routes.

Mirrors the full production RAG pipeline from ``scripts/chat.py`` (query
summarization, embedding, semantic cache, Qdrant search with allowlisted
metadata filters, optional reranking, prompt-injection chunk sanitization,
grounded LLM generation/streaming, secret redaction, and LangSmith tracing)
while keeping every adapter injectable for offline unit tests.
"""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

from ..core.config.settings import AppSettings, get_settings
from ..core.dependency.providers import (
    get_llm,
    get_query_summarizer,
    get_semantic_cache,
    run_startup_health_checks,
)
from ..core.logging.setup import get_logger
from ..core.observability import (
    record_feedback,
    resolve_prompt_template,
    trace_scope,
    trace_span,
)
from ..core.security.guard import (
    UNTRUSTED_BEGIN,
    UNTRUSTED_END,
    UNTRUSTED_RULE,
    WITHHELD_NOTE,
    redact_secrets,
    sanitize_chunks,
)
from ..domains.infrastructure.embed.factory import build_embed
from ..domains.infrastructure.ingestion.factory import available_loaders
from ..domains.infrastructure.ingestion.service import IngestionService
from ..domains.infrastructure.llm.base import BaseLangChainLLM
from ..domains.infrastructure.mcp_github.agent import GitHubQAAgent, build_github_agent
from ..domains.infrastructure.reranker.factory import build_reranker
from ..domains.infrastructure.vector_store.factory import build_vector_store
from ..domains.interfaces.embed.base import BaseEmbed
from ..domains.interfaces.llm.base import BaseLLM, Message
from ..domains.interfaces.metadata_filter.base import parse_filter_conditions
from ..domains.interfaces.query_summarizer.base import BaseQuerySummarizer
from ..domains.interfaces.reranker.base import BaseReranker
from ..domains.interfaces.semantic_cache.base import BaseSemanticCache
from ..domains.interfaces.vector_store.base import BaseVectorStore, SearchQuery, SearchResult
from .schemas import (
    ChatRequest,
    ChatResponse,
    ConfigSummaryResponse,
    DocumentsListResponse,
    EvaluationHistoryResponse,
    FeedbackRequest,
    FeedbackResponse,
    GitHubAskRequest,
    GitHubAskResponse,
    HealthResponse,
    IngestResponse,
    SourceChunk,
    StagedFileItem,
)

_log = get_logger("project6_1.api").bind(component="api_service")

_FETCH_K = 20
_HISTORY_TURNS = 4
_CACHE_SCOPE = "web-api"

_GROUNDED_PROMPT_TEMPLATE = (
    "Answer the user's question using ONLY the context below. "
    "Cite sources like [1], [2] when you use them. If the context "
    "does not contain the answer, say so plainly. "
    f"{UNTRUSTED_RULE}"
)


@dataclass
class AppState:
    """Lazy-initialized dependency holder; all fields can be injected in tests."""

    settings: AppSettings = field(default_factory=get_settings)
    llm: BaseLLM | None = None
    embed: BaseEmbed | None = None
    vector_store: BaseVectorStore | None = None
    summarizer: BaseQuerySummarizer | None = None
    cache: BaseSemanticCache | None = None
    reranker: BaseReranker | None = None
    ingestion_service: IngestionService | None = None
    github_agent: GitHubQAAgent | None = None
    results_dir: Path = field(default_factory=lambda: Path("results"))
    health_checker: Callable[[AppSettings], Any] | None = None
    _cache_initialized: bool = False
    _reranker_initialized: bool = False

    def get_llm(self) -> BaseLLM:
        if self.llm is None:
            self.llm = get_llm()
        return self.llm

    def get_embed(self) -> BaseEmbed:
        if self.embed is None:
            self.embed = build_embed(self.settings)
        return self.embed

    def get_vector_store(self) -> BaseVectorStore:
        if self.vector_store is None:
            self.vector_store = build_vector_store(self.settings)
        return self.vector_store

    def get_summarizer(self) -> BaseQuerySummarizer:
        if self.summarizer is None:
            self.summarizer = get_query_summarizer()
        return self.summarizer

    def get_cache(self) -> BaseSemanticCache | None:
        if not self._cache_initialized and self.cache is None:
            self._cache_initialized = True
            self.cache = get_semantic_cache()
        return self.cache

    def get_reranker(self) -> BaseReranker | None:
        if not self._reranker_initialized and self.reranker is None:
            self._reranker_initialized = True
            try:
                self.reranker = build_reranker(self.settings)
            except Exception as exc:
                _log.info("api_reranker_unavailable", error=f"{type(exc).__name__}: {exc}")
                self.reranker = None
        return self.reranker

    def get_ingestion_service(self) -> IngestionService:
        if self.ingestion_service is None:
            self.ingestion_service = IngestionService(
                self.settings,
                embed=self.embed,
                vector_store=self.vector_store,
            )
        return self.ingestion_service

    def get_github_agent(self) -> GitHubQAAgent:
        if self.github_agent is None:
            self.github_agent = build_github_agent(self.settings)
        return self.github_agent


class RagPipelineService:
    """Orchestrates API requests against the project's hexagonal components."""

    def __init__(self, state: AppState) -> None:
        self._state = state

    # ---- Health & Config -----------------------------------------------------

    async def health(self) -> HealthResponse:
        checker = self._state.health_checker or run_startup_health_checks
        statuses = cast("dict[str, str]", await checker(self._state.settings))
        has_failure = any(status.startswith("failed") for status in statuses.values())
        return HealthResponse(
            status="degraded" if has_failure else "ok",
            app_env=self._state.settings.app_env,
            app_version=self._state.settings.app_version,
            components=statuses,
        )

    def config_summary(self) -> ConfigSummaryResponse:
        s = self._state.settings
        return ConfigSummaryResponse(
            app_env=s.app_env,
            app_version=s.app_version,
            llm_provider=s.llm_provider.value,
            llm_model=s.llm_model,
            embed_provider=s.embed_provider.value,
            vector_store_provider=s.vector_store_provider,
            qdrant_collection=s.qdrant_collection_name,
            reranker_provider=s.rerank_provider.value,
            rerank_top_k=s.rerank_top_k,
            cache_enabled=s.cache_enabled,
            query_summarizer_enabled=s.query_summarizer_enabled,
            allowed_metadata_filter_fields=sorted(s.allowed_metadata_filter_fields),
            langsmith_enabled=s.langsmith_enabled,
            langsmith_project=s.langsmith_project,
            supported_file_types=list(available_loaders()),
            github_owner_allowlist=list(s.github_owner_allowlist_entries),
            mcp_public_mode=s.mcp_public_mode,
        )

    # ---- RAG Chat (Standard + SSE Streaming) ---------------------------------

    def _validate_filter(self, raw_filter: dict[str, Any] | None) -> None:
        if raw_filter is None:
            return
        parse_filter_conditions(
            raw_filter,
            allowed_fields=self._state.settings.allowed_metadata_filter_fields,
        )

    @staticmethod
    def _to_source_chunks(results: list[SearchResult]) -> list[SourceChunk]:
        chunks: list[SourceChunk] = []
        for idx, res in enumerate(results, start=1):
            meta = dict(res.get("metadata") or {})
            raw_page = meta.get("page")
            page = (
                raw_page if isinstance(raw_page, int) and not isinstance(raw_page, bool) else None
            )
            raw_kind = meta.get("kind")
            kind = raw_kind if isinstance(raw_kind, str) else None
            chunks.append(
                SourceChunk(
                    index=idx,
                    id=str(res["id"]),
                    score=round(float(res["score"]), 4),
                    text=str(res["text"]),
                    source=str(meta.get("source", "?")),
                    page=page,
                    kind=kind,
                    metadata=meta,
                )
            )
        return chunks

    @staticmethod
    def _build_grounded_messages(
        *,
        question: str,
        results: list[SearchResult],
        history: list[Message],
        prompt_template: str,
    ) -> tuple[list[Message], int]:
        sanitized_texts = sanitize_chunks([r["text"] for r in results])
        withheld = sum(1 for chunk in sanitized_texts if chunk == WITHHELD_NOTE)
        blocks: list[str] = []
        for idx, (res, text) in enumerate(zip(results, sanitized_texts, strict=True), start=1):
            meta = res.get("metadata") or {}
            label_parts = [str(meta.get("source", "?"))]
            if meta.get("page") is not None:
                label_parts.append(f"p.{meta['page']}")
            if meta.get("kind"):
                label_parts.append(str(meta["kind"]))
            blocks.append(f"[{idx}] ({' '.join(label_parts)})\n{text}")
        context = "\n\n---\n\n".join(blocks)
        system = f"{prompt_template}\n\n{UNTRUSTED_BEGIN}\n{context}\n{UNTRUSTED_END}"
        messages: list[Message] = [
            Message(role="system", content=system),
            *history[-_HISTORY_TURNS * 2 :],
            Message(role="user", content=question),
        ]
        return messages, withheld

    async def chat(self, req: ChatRequest) -> ChatResponse:
        """Run one complete RAG turn and return the grounded response."""
        started = time.perf_counter()
        self._validate_filter(req.filter)

        thread_id = req.thread_id or str(uuid.uuid4())
        session_id = req.session_id or thread_id
        s = self._state.settings
        prompt_ref = resolve_prompt_template(
            "rag_api_grounded",
            default_template=_GROUNDED_PROMPT_TEMPLATE,
            version="local-v1",
            settings=s,
        )
        stats: list[str] = []
        history = [Message(role=m.role, content=m.content) for m in req.history]

        with trace_scope(
            thread_id=thread_id,
            session_id=session_id,
            user_id=req.user_id,
            prompt_name=prompt_ref.name,
            prompt_version=prompt_ref.version,
            tags=("interface:fastapi", "pipeline:rag", *req.tags),
            metadata={
                "collection": s.qdrant_collection_name,
                "top_k": req.top_k,
                "use_cache": req.use_cache,
                "use_reranker": req.use_reranker,
                "has_filter": req.filter is not None,
            },
            settings=s,
        ):
            async with trace_span(
                "api.rag_chat",
                run_type="chain",
                inputs={
                    "question": req.question,
                    "filter": req.filter,
                    "top_k": req.top_k,
                    "history_messages": len(history),
                },
                tags=["interface:fastapi", "pipeline:rag"],
                metadata=prompt_ref.to_metadata(),
                settings=s,
            ) as root_span:
                run_id = root_span.run_id
                effective = req.question
                summarized_query: str | None = None

                if s.query_summarizer_enabled:
                    summarized = await self._state.get_summarizer().summarize(req.question)
                    effective = summarized["text"]
                    if summarized["was_summarized"]:
                        summarized_query = effective
                        stats.append(f"summary: {len(req.question)} -> {len(effective)} chars")

                embedding = await self._state.get_embed().generate_embedding({"text": effective})

                cache = self._state.get_cache() if req.use_cache else None
                if cache is not None and req.filter is None:
                    hit = await cache.lookup(embedding, scope=_CACHE_SCOPE)
                    if hit is not None:
                        clean_cached = redact_secrets(hit["answer"])
                        sim = round(hit["similarity"], 4)
                        stats.append(f"cache HIT ({sim:.3f})")
                        root_span.record_state_transition(
                            "semantic_cache_hit", after={"similarity": sim}
                        )
                        root_span.set_outputs({"answer": clean_cached, "cache_hit": True})
                        return ChatResponse(
                            answer=clean_cached,
                            thread_id=thread_id,
                            run_id=run_id,
                            sources=[],
                            cache_hit=True,
                            cache_similarity=sim,
                            summarized_query=summarized_query,
                            withheld_chunks=0,
                            latency_ms=round((time.perf_counter() - started) * 1000, 2),
                            stats=stats,
                        )

                search_query: SearchQuery = {
                    "query_embedding": embedding,
                    "top_k": max(_FETCH_K, req.top_k),
                    "filter": req.filter,
                }
                results = await self._state.get_vector_store().search(search_query)
                stats.append(f"search: {len(results)} hits")
                root_span.record_state_transition("retrieved", after={"hits": len(results)})

                if not results:
                    no_docs_msg = (
                        "You are a helpful assistant. The knowledge base has no relevant "
                        "documents for this question; say so briefly."
                    )
                    raw_answer = await self._state.get_llm().generate(
                        [
                            Message(role="system", content=no_docs_msg),
                            *history[-_HISTORY_TURNS * 2 :],
                            Message(role="user", content=req.question),
                        ]
                    )
                    answer = redact_secrets(raw_answer)
                    root_span.set_outputs({"answer": answer, "sources": 0})
                    return ChatResponse(
                        answer=answer,
                        thread_id=thread_id,
                        run_id=run_id,
                        sources=[],
                        summarized_query=summarized_query,
                        latency_ms=round((time.perf_counter() - started) * 1000, 2),
                        stats=stats,
                    )

                reranker = self._state.get_reranker() if req.use_reranker else None
                if reranker is not None:
                    try:
                        reranked = await reranker.rerank(
                            {"query": effective, "documents": [r["text"] for r in results]},
                            top_k=req.top_k,
                        )
                        results = [
                            results[r["index"]] for r in reranked if r["index"] < len(results)
                        ][: req.top_k]
                        stats.append(f"rerank: kept {len(results)}")
                    except Exception as exc:
                        _log.warning("api_rerank_fallback", error=f"{type(exc).__name__}: {exc}")
                        results = results[: req.top_k]
                else:
                    results = results[: req.top_k]

                messages, withheld = self._build_grounded_messages(
                    question=req.question,
                    results=results,
                    history=history,
                    prompt_template=prompt_ref.template,
                )
                if withheld:
                    stats.append(f"guard: {withheld} chunk(s) withheld")

                raw_answer = await self._state.get_llm().generate(messages)
                answer = redact_secrets(raw_answer)

                if cache is not None and req.filter is None:
                    await cache.store(
                        query=req.question,
                        answer=answer,
                        embedding=embedding,
                        scope=_CACHE_SCOPE,
                    )
                    stats.append("cache: stored")

                sources = self._to_source_chunks(results)
                root_span.set_outputs(
                    {
                        "answer": answer,
                        "cache_hit": False,
                        "sources": len(sources),
                        "withheld_chunks": withheld,
                    }
                )
                return ChatResponse(
                    answer=answer,
                    thread_id=thread_id,
                    run_id=run_id,
                    sources=sources,
                    cache_hit=False,
                    summarized_query=summarized_query,
                    withheld_chunks=withheld,
                    latency_ms=round((time.perf_counter() - started) * 1000, 2),
                    stats=stats,
                )

    async def chat_stream(self, req: ChatRequest) -> AsyncIterator[str]:
        """Yield SSE events (``metadata``, ``token``, ``done``, ``error``) for one RAG turn."""
        started = time.perf_counter()
        self._validate_filter(req.filter)

        thread_id = req.thread_id or str(uuid.uuid4())
        session_id = req.session_id or thread_id
        s = self._state.settings
        prompt_ref = resolve_prompt_template(
            "rag_api_grounded",
            default_template=_GROUNDED_PROMPT_TEMPLATE,
            version="local-v1",
            settings=s,
        )
        stats: list[str] = []
        history = [Message(role=m.role, content=m.content) for m in req.history]

        with trace_scope(
            thread_id=thread_id,
            session_id=session_id,
            user_id=req.user_id,
            prompt_name=prompt_ref.name,
            prompt_version=prompt_ref.version,
            tags=("interface:fastapi", "pipeline:rag", "streaming", *req.tags),
            metadata={"collection": s.qdrant_collection_name, "top_k": req.top_k},
            settings=s,
        ):
            async with trace_span(
                "api.rag_chat_stream",
                run_type="chain",
                inputs={"question": req.question, "filter": req.filter, "top_k": req.top_k},
                tags=["interface:fastapi", "pipeline:rag", "streaming"],
                metadata=prompt_ref.to_metadata(),
                settings=s,
            ) as root_span:
                run_id = root_span.run_id
                effective = req.question
                summarized_query: str | None = None

                if s.query_summarizer_enabled:
                    summarized = await self._state.get_summarizer().summarize(req.question)
                    effective = summarized["text"]
                    if summarized["was_summarized"]:
                        summarized_query = effective
                        stats.append(f"summary: {len(req.question)} -> {len(effective)} chars")

                embedding = await self._state.get_embed().generate_embedding({"text": effective})
                cache = self._state.get_cache() if req.use_cache else None
                if cache is not None and req.filter is None:
                    hit = await cache.lookup(embedding, scope=_CACHE_SCOPE)
                    if hit is not None:
                        clean_cached = redact_secrets(hit["answer"])
                        sim = round(hit["similarity"], 4)
                        stats.append(f"cache HIT ({sim:.3f})")
                        yield _sse_event(
                            "metadata",
                            {
                                "thread_id": thread_id,
                                "run_id": run_id,
                                "sources": [],
                                "cache_hit": True,
                                "cache_similarity": sim,
                                "summarized_query": summarized_query,
                                "withheld_chunks": 0,
                                "stats": stats,
                            },
                        )
                        yield _sse_event("token", {"text": clean_cached})
                        latency_ms = round((time.perf_counter() - started) * 1000, 2)
                        root_span.set_outputs({"answer": clean_cached, "cache_hit": True})
                        yield _sse_event(
                            "done",
                            {
                                "thread_id": thread_id,
                                "run_id": run_id,
                                "latency_ms": latency_ms,
                                "stats": stats,
                            },
                        )
                        return

                results = await self._state.get_vector_store().search(
                    {
                        "query_embedding": embedding,
                        "top_k": max(_FETCH_K, req.top_k),
                        "filter": req.filter,
                    }
                )
                stats.append(f"search: {len(results)} hits")

                if results:
                    reranker = self._state.get_reranker() if req.use_reranker else None
                    if reranker is not None:
                        try:
                            reranked = await reranker.rerank(
                                {"query": effective, "documents": [r["text"] for r in results]},
                                top_k=req.top_k,
                            )
                            results = [
                                results[r["index"]] for r in reranked if r["index"] < len(results)
                            ][: req.top_k]
                            stats.append(f"rerank: kept {len(results)}")
                        except Exception:
                            results = results[: req.top_k]
                    else:
                        results = results[: req.top_k]

                    messages, withheld = self._build_grounded_messages(
                        question=req.question,
                        results=results,
                        history=history,
                        prompt_template=prompt_ref.template,
                    )
                    if withheld:
                        stats.append(f"guard: {withheld} chunk(s) withheld")
                else:
                    withheld = 0
                    messages = [
                        Message(
                            role="system",
                            content=(
                                "You are a helpful assistant. The knowledge base has no relevant "
                                "documents for this question; say so briefly."
                            ),
                        ),
                        *history[-_HISTORY_TURNS * 2 :],
                        Message(role="user", content=req.question),
                    ]

                sources = self._to_source_chunks(results)
                yield _sse_event(
                    "metadata",
                    {
                        "thread_id": thread_id,
                        "run_id": run_id,
                        "sources": [src.model_dump() for src in sources],
                        "cache_hit": False,
                        "cache_similarity": None,
                        "summarized_query": summarized_query,
                        "withheld_chunks": withheld,
                        "stats": stats,
                    },
                )

                llm = self._state.get_llm()
                collected: list[str] = []
                if isinstance(llm, BaseLangChainLLM):
                    async for chunk in llm.astream(messages):
                        safe_chunk = redact_secrets(chunk)
                        collected.append(safe_chunk)
                        yield _sse_event("token", {"text": safe_chunk})
                else:
                    full = redact_secrets(await llm.generate(messages))
                    collected.append(full)
                    yield _sse_event("token", {"text": full})

                answer = redact_secrets("".join(collected))
                if results and cache is not None and req.filter is None:
                    await cache.store(
                        query=req.question,
                        answer=answer,
                        embedding=embedding,
                        scope=_CACHE_SCOPE,
                    )
                    stats.append("cache: stored")

                latency_ms = round((time.perf_counter() - started) * 1000, 2)
                root_span.set_outputs(
                    {
                        "answer": answer,
                        "cache_hit": False,
                        "sources": len(sources),
                        "withheld_chunks": withheld,
                    }
                )
                yield _sse_event(
                    "done",
                    {
                        "thread_id": thread_id,
                        "run_id": run_id,
                        "latency_ms": latency_ms,
                        "stats": stats,
                    },
                )

    # ---- Feedback ------------------------------------------------------------

    def submit_feedback(self, req: FeedbackRequest) -> FeedbackResponse:
        recorded = record_feedback(
            req.run_id,
            req.key,
            score=req.score,
            value=req.value,
            comment=req.comment,
            settings=self._state.settings,
        )
        return FeedbackResponse(recorded=recorded, run_id=req.run_id, key=req.key)

    # ---- Documents & Ingestion -----------------------------------------------

    def list_documents(self) -> DocumentsListResponse:
        upload_dir = Path(self._state.settings.ingest_upload_dir).resolve()
        supported = set(available_loaders())
        items: list[StagedFileItem] = []
        total_bytes = 0
        if upload_dir.exists():
            for path in sorted(p for p in upload_dir.rglob("*") if p.is_file()):
                if path.name.upper() == "ARCHITECTURE.MD":
                    continue
                size = path.stat().st_size
                ext = path.suffix.lstrip(".").lower()
                total_bytes += size
                items.append(
                    StagedFileItem(
                        filename=path.name,
                        file_type=ext or "unknown",
                        size_bytes=size,
                        supported=ext in supported,
                    )
                )
        return DocumentsListResponse(
            upload_dir=str(upload_dir),
            supported_types=sorted(supported),
            files=items,
            total_bytes=total_bytes,
        )

    async def ingest_bytes(
        self,
        data: bytes,
        *,
        filename: str,
        index: bool = True,
    ) -> IngestResponse:
        started = time.perf_counter()
        service = self._state.get_ingestion_service()
        if index:
            result = await service.ingest_and_index(data, filename=filename)
        else:
            result = service.ingest(data, filename=filename)
        return self._to_ingest_response(result, indexed=index, started=started)

    async def ingest_url(self, *, url: str, index: bool = True) -> IngestResponse:
        started = time.perf_counter()
        service = self._state.get_ingestion_service()
        if index:
            result = await service.ingest_and_index(url)
        else:
            result = service.ingest(url)
        return self._to_ingest_response(result, indexed=index, started=started)

    @staticmethod
    def _to_ingest_response(
        result: Any,
        *,
        indexed: bool,
        started: float,
    ) -> IngestResponse:
        files = [
            StagedFileItem(
                filename=str(f["filename"]),
                file_type=str(f["file_type"]),
                size_bytes=int(f["size_bytes"]),
                supported=True,
            )
            for f in result["files"]
        ]
        return IngestResponse(
            files=files,
            document_count=len(result["documents"]),
            chunk_count=len(result["chunks"]),
            indexed=indexed and bool(result["chunks"]),
            warnings=list(result.get("warnings", [])),
            latency_ms=round((time.perf_counter() - started) * 1000, 2),
        )

    # ---- GitHub MCP Q&A ------------------------------------------------------

    async def github_ask(self, req: GitHubAskRequest) -> GitHubAskResponse:
        started = time.perf_counter()
        thread_id = req.thread_id or str(uuid.uuid4())
        agent = self._state.get_github_agent()
        answer = await agent.ask(
            req.prompt,
            thread_id=thread_id,
            session_id=req.session_id or thread_id,
            user_id=req.user_id,
        )
        return GitHubAskResponse(
            text=answer.text,
            audit=list(answer.audit),
            input_tokens=answer.input_tokens,
            output_tokens=answer.output_tokens,
            stopped_reason=answer.stopped_reason,
            run_id=answer.run_id,
            thread_id=thread_id,
            latency_ms=round((time.perf_counter() - started) * 1000, 2),
        )

    # ---- Evaluation History --------------------------------------------------

    def evaluation_history(self) -> EvaluationHistoryResponse:
        history_path = self._state.results_dir / "history.json"
        if not history_path.is_file():
            return EvaluationHistoryResponse(runs=[], total_runs=0)
        try:
            raw = json.loads(history_path.read_text(encoding="utf-8"))
        except Exception as exc:
            _log.warning("eval_history_read_failed", error=f"{type(exc).__name__}: {exc}")
            return EvaluationHistoryResponse(runs=[], total_runs=0)

        runs_raw: Any = (
            cast("dict[str, Any]", raw).get("runs", []) if isinstance(raw, dict) else raw
        )
        runs: list[dict[str, Any]] = (
            [
                dict(cast("dict[str, Any]", item))
                for item in cast("list[Any]", runs_raw)
                if isinstance(item, dict)
            ]
            if isinstance(runs_raw, list)
            else []
        )
        # Most recent runs first for the dashboard.
        runs.reverse()
        return EvaluationHistoryResponse(runs=runs, total_runs=len(runs))


def _sse_event(event: str, payload: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
