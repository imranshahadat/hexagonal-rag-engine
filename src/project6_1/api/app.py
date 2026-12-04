"""FastAPI application factory, middleware, lifespan hooks, and frontend mounting."""

from __future__ import annotations

import time
import uuid
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from ..core.config.settings import AppSettings, get_settings
from ..core.exceptions.base import AppError
from ..core.logging.setup import configure_logging
from ..core.observability import configure_langsmith, flush_traces
from ..domains.interfaces.metadata_filter.base import MetadataFilterError
from .routes import error_response_for, router
from .services import AppState, RagPipelineService


def _default_frontend_dir() -> Path:
    for candidate in (
        Path(__file__).resolve().parents[3] / "frontend",
        Path.cwd() / "frontend",
    ):
        if candidate.is_dir():
            return candidate
    return Path(__file__).resolve().parents[3] / "frontend"


DEFAULT_FRONTEND_DIR: Path = _default_frontend_dir()


def create_app(
    settings: AppSettings | None = None,
    *,
    state: AppState | None = None,
    frontend_dir: Path | None = None,
) -> FastAPI:
    """Create and configure the Project6 FastAPI ASGI application."""
    resolved_settings = settings or (state.settings if state is not None else get_settings())
    app_state = state or AppState(settings=resolved_settings)
    ui_dir = frontend_dir or DEFAULT_FRONTEND_DIR

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncGenerator[None, None]:
        configure_logging(json_renderer=resolved_settings.app_env.lower() != "dev")
        configure_langsmith(resolved_settings)
        try:
            yield
        finally:
            flush_traces()

    application = FastAPI(
        title="Project6 — Enterprise LLM & RAG Platform",
        version=resolved_settings.app_version,
        description=(
            "Hexagonal LLM, RAG ingestion/retrieval, Redis semantic cache, "
            "guarded GitHub MCP Q&A agent, and LangSmith observability API."
        ),
        lifespan=lifespan,
    )
    application.state.app_state = app_state
    application.state.rag_service = RagPipelineService(app_state)

    application.add_middleware(
        CORSMiddleware,
        allow_origins=resolved_settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.middleware("http")
    async def request_timing_middleware(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        req_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
        started = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
        response.headers["X-Request-ID"] = req_id
        response.headers["X-Process-Time-Ms"] = str(elapsed_ms)
        return response

    @application.exception_handler(AppError)
    async def handle_app_error(_request: Request, exc: AppError) -> JSONResponse:
        return error_response_for(exc)

    @application.exception_handler(MetadataFilterError)
    async def handle_filter_error(_request: Request, exc: MetadataFilterError) -> JSONResponse:
        return error_response_for(exc)

    application.include_router(router)

    if ui_dir.is_dir():
        application.mount("/static", StaticFiles(directory=str(ui_dir)), name="frontend-static")

        index_file = ui_dir / "index.html"

        @application.get("/", include_in_schema=False)
        async def serve_frontend() -> Response:
            if index_file.is_file():
                return FileResponse(str(index_file))
            return JSONResponse({"message": "Project6 API running. Visit /docs for OpenAPI."})

    return application


# Module-level ASGI app for `uvicorn project6_1.api.app:app --reload`.
app: FastAPI = create_app()


def run_server() -> None:
    """Console entry point (`project6-api`) launching Uvicorn from AppSettings."""
    import uvicorn

    settings = get_settings()
    uvicorn.run(
        "project6_1.api.app:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.app_env.lower() == "dev",
    )
