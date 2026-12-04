"""FastAPI driving adapter exposing RAG chat, ingestion, MCP agent, and health APIs."""

from __future__ import annotations

from .app import app, create_app, run_server
from .services import AppState, RagPipelineService

__all__ = ["AppState", "RagPipelineService", "app", "create_app", "run_server"]
