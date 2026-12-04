"""FastAPI v1 REST and SSE endpoints for RAG chat, ingestion, GitHub MCP, and ops."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, Request, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse

from ..core.exceptions.base import APIKeyMissingError, AppError, ConfigError
from ..core.exceptions.ingestion import (
    FileTooLargeError,
    IngestionError,
    UnsupportedFileTypeError,
)
from ..core.exceptions.llm import (
    LLMAuthError,
    LLMContextLengthError,
    LLMError,
    LLMInvalidRequestError,
    LLMRateLimitError,
)
from ..core.exceptions.mcp import McpConnectionError, McpToolError
from ..core.exceptions.vector_store import VectorStoreError
from ..core.security.guard import redact_secrets
from ..domains.interfaces.metadata_filter.base import MetadataFilterError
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
    IngestUrlRequest,
)
from .services import RagPipelineService

router = APIRouter(prefix="/api/v1", tags=["project6"])


def get_service(request: Request) -> RagPipelineService:
    """Resolve the request-scoped :class:`RagPipelineService` from ``app.state``."""
    return request.app.state.rag_service


ServiceDep = Annotated[RagPipelineService, Depends(get_service)]


# ---- Health & Configuration --------------------------------------------------


@router.get("/health", response_model=HealthResponse, tags=["system"])
async def health(service: ServiceDep) -> HealthResponse:
    """Run dependency health checks across LLM, embedder, Qdrant, Redis, and LangSmith."""
    return await service.health()


@router.get("/config", response_model=ConfigSummaryResponse, tags=["system"])
async def config_summary(service: ServiceDep) -> ConfigSummaryResponse:
    """Return active, secret-free configuration for frontend hydration."""
    return service.config_summary()


# ---- RAG Chat & Feedback -----------------------------------------------------


@router.post("/chat", response_model=ChatResponse, tags=["rag"])
async def chat(payload: ChatRequest, service: ServiceDep) -> ChatResponse:
    """Run one grounded RAG turn (summarizer -> embed -> cache -> search -> rerank -> LLM)."""
    return await service.chat(payload)


@router.post("/chat/stream", tags=["rag"])
async def chat_stream(payload: ChatRequest, service: ServiceDep) -> StreamingResponse:
    """Stream one grounded RAG turn via Server-Sent Events (metadata, token, done)."""

    async def _stream() -> AsyncIterator[str]:
        async for chunk in service.chat_stream(payload):
            yield chunk

    return StreamingResponse(
        _stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/feedback", response_model=FeedbackResponse, tags=["observability"])
async def feedback(payload: FeedbackRequest, service: ServiceDep) -> FeedbackResponse:
    """Record thumbs up/down or numeric feedback on a LangSmith trace run."""
    return service.submit_feedback(payload)


# ---- Document Ingestion & Knowledge Base -------------------------------------


@router.get("/documents", response_model=DocumentsListResponse, tags=["documents"])
async def list_documents(service: ServiceDep) -> DocumentsListResponse:
    """List staged files in the upload directory and supported loader types."""
    return service.list_documents()


@router.post("/documents/upload", response_model=IngestResponse, tags=["documents"])
async def upload_document(
    service: ServiceDep,
    file: Annotated[UploadFile, File(description="Document to stage, parse, split, and index")],
    index: Annotated[bool, Form()] = True,
) -> IngestResponse:
    """Upload a file via multipart form data and run the ingestion pipeline."""
    raw = await file.read()
    filename = file.filename or "upload.txt"
    return await service.ingest_bytes(raw, filename=filename, index=index)


@router.post("/documents/ingest-url", response_model=IngestResponse, tags=["documents"])
async def ingest_url(payload: IngestUrlRequest, service: ServiceDep) -> IngestResponse:
    """Fetch an SSRF-validated http(s):// document URL and run the ingestion pipeline."""
    return await service.ingest_url(url=payload.url, index=payload.index)


# ---- GitHub MCP Q&A Agent ----------------------------------------------------


@router.post("/github/ask", response_model=GitHubAskResponse, tags=["mcp-github"])
async def github_ask(payload: GitHubAskRequest, service: ServiceDep) -> GitHubAskResponse:
    """Ask a question about configured GitHub repositories through the guarded MCP agent."""
    return await service.github_ask(payload)


# ---- Evaluation History ------------------------------------------------------


@router.get("/evaluations/history", response_model=EvaluationHistoryResponse, tags=["evaluations"])
async def evaluation_history(service: ServiceDep) -> EvaluationHistoryResponse:
    """Return historical DeepEval/GEval benchmark runs from ``results/history.json``."""
    return service.evaluation_history()


# ---- Domain Exception -> HTTP Status Mapping ---------------------------------


def error_response_for(exc: Exception) -> JSONResponse:
    """Translate domain exceptions into clean, secret-redacted JSON HTTP responses."""
    status = 500
    if isinstance(exc, FileTooLargeError):
        status = 413
    elif isinstance(exc, UnsupportedFileTypeError):
        status = 415
    elif isinstance(exc, (MetadataFilterError, LLMInvalidRequestError, LLMContextLengthError)):
        status = 400
    elif isinstance(exc, (APIKeyMissingError, ConfigError)):
        status = 503
    elif isinstance(exc, LLMAuthError):
        status = 502
    elif isinstance(exc, LLMRateLimitError):
        status = 429
    elif isinstance(
        exc, (IngestionError, VectorStoreError, LLMError, McpConnectionError, McpToolError)
    ):
        status = 502
    elif isinstance(exc, AppError):
        status = 400

    return JSONResponse(
        status_code=status,
        content={
            "error": type(exc).__name__,
            "detail": redact_secrets(str(exc)),
        },
    )
