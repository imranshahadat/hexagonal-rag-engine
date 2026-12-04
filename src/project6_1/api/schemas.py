"""Pydantic v2 request and response schemas for the Project6 FastAPI layer."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class ChatHistoryMessage(BaseModel):
    """One prior conversation turn supplied by the client."""

    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=16_000)


class ChatRequest(BaseModel):
    """Input payload for RAG chat generation (standard or SSE streaming)."""

    question: str = Field(min_length=1, max_length=8_000)
    thread_id: str | None = Field(default=None, max_length=128)
    session_id: str | None = Field(default=None, max_length=128)
    user_id: str | None = Field(default=None, max_length=128)
    history: list[ChatHistoryMessage] = Field(
        default_factory=list[ChatHistoryMessage], max_length=20
    )
    filter: dict[str, Any] | None = None
    top_k: int = Field(default=4, ge=1, le=20)
    use_cache: bool = True
    use_reranker: bool = True
    tags: list[str] = Field(default_factory=list, max_length=16)


class SourceChunk(BaseModel):
    """One retrieved (and optionally reranked) document chunk shown as a citation."""

    index: int
    id: str
    score: float
    text: str
    source: str = "?"
    page: int | None = None
    kind: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class ChatResponse(BaseModel):
    """Grounded RAG answer with provenance, pipeline telemetry, and LangSmith IDs."""

    answer: str
    thread_id: str
    run_id: str | None = None
    sources: list[SourceChunk] = Field(default_factory=list[SourceChunk])
    cache_hit: bool = False
    cache_similarity: float | None = None
    summarized_query: str | None = None
    withheld_chunks: int = 0
    latency_ms: float
    stats: list[str] = Field(default_factory=list)


class FeedbackRequest(BaseModel):
    """Human or automated feedback attached to a traced LangSmith run."""

    run_id: str = Field(min_length=1, max_length=128)
    key: str = Field(default="user_feedback", min_length=1, max_length=64)
    score: float | None = Field(default=None, ge=0.0, le=1.0)
    value: str | None = Field(default=None, max_length=64)
    comment: str | None = Field(default=None, max_length=2_000)


class FeedbackResponse(BaseModel):
    """Confirmation of whether feedback was delivered to LangSmith."""

    recorded: bool
    run_id: str
    key: str


class IngestUrlRequest(BaseModel):
    """Payload to stage (and optionally embed/index) a remote http(s):// document."""

    url: str = Field(min_length=8, max_length=2_048)
    index: bool = True


class StagedFileItem(BaseModel):
    """Metadata for one staged document inside INGEST_UPLOAD_DIR."""

    filename: str
    file_type: str
    size_bytes: int
    supported: bool = True


class IngestResponse(BaseModel):
    """Summary returned after document upload/URL ingestion."""

    files: list[StagedFileItem]
    document_count: int
    chunk_count: int
    indexed: bool
    warnings: list[str] = Field(default_factory=list)
    latency_ms: float


class DocumentsListResponse(BaseModel):
    """Inventory of currently staged documents and supported loader extensions."""

    upload_dir: str
    supported_types: list[str]
    files: list[StagedFileItem]
    total_bytes: int


class GitHubAskRequest(BaseModel):
    """Question routed to the read-only GitHub MCP Q&A agent."""

    prompt: str = Field(min_length=1, max_length=2_000)
    thread_id: str | None = Field(default=None, max_length=128)
    session_id: str | None = Field(default=None, max_length=128)
    user_id: str | None = Field(default=None, max_length=128)


class GitHubAskResponse(BaseModel):
    """Guarded GitHub MCP agent reply plus token usage and security audit trail."""

    text: str
    audit: list[str] = Field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    stopped_reason: str | None = None
    run_id: str | None = None
    thread_id: str
    latency_ms: float


class HealthResponse(BaseModel):
    """Aggregate startup/runtime health check report."""

    status: Literal["ok", "degraded"]
    app_env: str
    app_version: str
    components: dict[str, str]


class ConfigSummaryResponse(BaseModel):
    """Secret-free runtime configuration summary used to hydrate the frontend UI."""

    app_env: str
    app_version: str
    llm_provider: str
    llm_model: str
    embed_provider: str
    vector_store_provider: str
    qdrant_collection: str
    reranker_provider: str
    rerank_top_k: int
    cache_enabled: bool
    query_summarizer_enabled: bool
    allowed_metadata_filter_fields: list[str]
    langsmith_enabled: bool
    langsmith_project: str
    supported_file_types: list[str]
    github_owner_allowlist: list[str]
    mcp_public_mode: bool


class EvaluationHistoryResponse(BaseModel):
    """Summary of historical evaluation runs loaded from ``results/history.json``."""

    runs: list[dict[str, Any]] = Field(default_factory=list[dict[str, Any]])
    total_runs: int = 0
