"""Wires the evaluation harness to the real ``project6_1`` RAG pipeline.

``build_default_agent`` resolves the application at runtime (importlib) and
constructs the same components production uses:

1. ``get_settings()`` — loads ``.env`` (QDRANT_URL, QDRANT_COLLECTION_NAME,
   EMBED_PROVIDER, LLM_PROVIDER, API keys, ...);
2. ``build_embed(settings)`` — the configured embedding provider;
3. ``build_vector_store(settings)`` — the configured Qdrant vector store
   holding the real ingested documents;
4. ``build_llm(settings)`` — the configured chat LLM that writes answers.

The application objects enter through the structural protocols in
``agents.py``, so this module never imports the application at
type-check time and the evaluation package stays strictly typed. A
``LLM_PROVIDER=fake`` configuration is rejected explicitly: the harness
must never evaluate scripted answers.
"""

from __future__ import annotations

import importlib
import logging
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any, cast

from .agents import (
    PipelineRagAgent,
    RagAgentProtocol,
    SupportsChat,
    SupportsEmbedding,
    SupportsVectorSearch,
)
from .config import EvalConfigError

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent

#: Application package and the settings field that must not be ``fake``.
_APP_PACKAGE = "project6_1"
_FAKE_LLM_PROVIDER = "fake"

_EMBED_FACTORY_MODULE = f"{_APP_PACKAGE}.domains.infrastructure.embed.factory"
_VECTOR_STORE_FACTORY_MODULE = f"{_APP_PACKAGE}.domains.infrastructure.vector_store.factory"
_LLM_FACTORY_MODULE = f"{_APP_PACKAGE}.domains.infrastructure.llm.factory"
_SETTINGS_MODULE = f"{_APP_PACKAGE}.core.config.settings"


def build_default_agent(top_k: int = 4, mode: str = "dataset") -> RagAgentProtocol:
    """Build the real pipeline agent from the application's own wiring.

    Reads the application settings (``.env``), constructs the configured
    embedder, Qdrant vector store and chat LLM, and returns a
    :class:`PipelineRagAgent` running against the real ingested data.

    Raises :class:`EvalConfigError` with an actionable message when the
    application is not importable, the settings are invalid, a component
    cannot be constructed, or ``LLM_PROVIDER`` is ``fake``.
    """
    settings = _load_settings()
    _reject_fake_llm(settings)

    embedder = _build_component(
        "embedding provider", _EMBED_FACTORY_MODULE, "build_embed", settings
    )
    store = _build_component(
        "vector store", _VECTOR_STORE_FACTORY_MODULE, "build_vector_store", settings
    )
    llm = _build_component("chat LLM", _LLM_FACTORY_MODULE, "build_llm", settings)

    agent = PipelineRagAgent(
        embedder=cast(SupportsEmbedding, embedder),
        store=cast(SupportsVectorSearch, store),
        llm=cast(SupportsChat, llm),
        top_k=top_k,
        mode=mode,
    )
    logger.info(
        "Real pipeline wired: llm=%s embed=%s store=%s collection=%s top_k=%d",
        _setting_text(settings, "llm_provider") or "unknown",
        _setting_text(settings, "embed_provider") or "unknown",
        _setting_text(settings, "vector_store_provider") or "unknown",
        _setting_text(settings, "qdrant_collection_name") or "unknown",
        agent.top_k,
    )
    return agent


def _load_settings() -> Any:
    """Import the application settings module and load ``.env`` settings."""
    module = _import_app_module(_SETTINGS_MODULE)
    get_settings = cast("Callable[[], Any]", module.get_settings)
    try:
        return get_settings()
    except Exception as exc:
        raise EvalConfigError(f"Could not load application settings (.env): {exc}") from exc


def _reject_fake_llm(settings: Any) -> None:
    """Refuse to evaluate against the scripted ``fake`` chat provider."""
    provider = str(_setting_text(settings, "llm_provider") or "").strip().lower()
    if provider == _FAKE_LLM_PROVIDER:
        raise EvalConfigError(
            "LLM_PROVIDER=fake would evaluate scripted answers, not the real "
            "pipeline. Set a real provider (openrouter, vercel, openai, gemini, "
            "cohere) in .env before running the evaluation."
        )


def _build_component(kind: str, module_path: str, factory_name: str, settings: Any) -> Any:
    """Import a factory module and construct one pipeline component."""
    module = _import_app_module(module_path)
    factory = cast("Callable[[Any], Any]", getattr(module, factory_name))
    try:
        return factory(settings)
    except Exception as exc:
        raise EvalConfigError(f"Failed to construct the {kind} for evaluation: {exc}") from exc


def _import_app_module(dotted: str) -> ModuleType:
    """Import an application module, adding ``src/`` to ``sys.path`` if needed."""
    try:
        return importlib.import_module(dotted)
    except ImportError:
        src_dir = REPO_ROOT / "src"
        src_path = str(src_dir)
        if (src_dir / _APP_PACKAGE).is_dir() and src_path not in sys.path:
            sys.path.insert(0, src_path)
    try:
        return importlib.import_module(dotted)
    except ImportError as exc:
        raise EvalConfigError(
            f"Cannot import {dotted!r}. Run the evaluation from the repository root "
            f"with the project virtualenv active so that {_APP_PACKAGE} is importable. "
            f"Underlying error: {exc}"
        ) from exc


def _setting_text(settings: Any, name: str) -> str | None:
    """Read a settings attribute as display text (enum-aware, never raises)."""
    try:
        value = getattr(settings, name)
        raw = value.value if hasattr(value, "value") else value
        text = str(raw).strip()
        return text or None
    except Exception:  # pragma: no cover - display only
        return None
