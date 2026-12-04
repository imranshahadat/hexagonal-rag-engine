"""Creates and caches the active LLM client for the application."""

from __future__ import annotations

from functools import lru_cache

from project6_1.core.config.settings import (
    AppSettings,
    LLMProviderEnum,
    get_settings,
    reset_settings_cache,
)

from ...domains.infrastructure.cache.factory import build_semantic_cache
from ...domains.infrastructure.llm.factory import build_llm
from ...domains.infrastructure.llm.query_summarizer import LLMQuerySummarizer
from ...domains.interfaces.llm.base import BaseLLM
from ...domains.interfaces.query_summarizer.base import BaseQuerySummarizer
from ...domains.interfaces.semantic_cache.base import BaseSemanticCache
from ..logging.setup import get_logger
from ..observability.langsmith import configure_langsmith, reset_langsmith_client

# Per-provider default base URLs. Providers that don't use an HTTP base URL
# (the in-process ``fake`` adapter, Google Gemini via the google-generativeai
# SDK) map to the empty string. These mirror the per-field defaults on
# ``AppSettings`` so there is a single source of truth for each value.
DEFAULT_BASE_URLS: dict[LLMProviderEnum, str] = {
    LLMProviderEnum.FAKE: "",
    LLMProviderEnum.OPENAI: "https://api.openai.com/v1",
    LLMProviderEnum.OPENROUTER: "https://openrouter.ai/api/v1",
    LLMProviderEnum.GEMINI: "",
    LLMProviderEnum.VERCEL: "https://ai-gateway.vercel.sh/v1",
    LLMProviderEnum.COHERE: "https://api.cohere.com/v2",
}

# Per-provider default model identifiers; same values as the corresponding
# ``*_model`` field defaults on ``AppSettings``.
DEFAULT_MODELS: dict[LLMProviderEnum, str] = {
    LLMProviderEnum.FAKE: "fake",
    LLMProviderEnum.OPENAI: "gpt-4o-mini",
    LLMProviderEnum.OPENROUTER: "openai/gpt-4o-mini",
    LLMProviderEnum.GEMINI: "gemini-1.5-flash",
    LLMProviderEnum.VERCEL: "openai/gpt-4o-mini",
    LLMProviderEnum.COHERE: "command-r-plus",
}


__all__ = [
    "DEFAULT_BASE_URLS",
    "DEFAULT_MODELS",
    "LLMProviderEnum",
    "get_llm",
    "get_query_summarizer",
    "get_semantic_cache",
    "reset_llm_cache",
    "reset_summarizer_cache",
    "run_startup_health_checks",
]


@lru_cache(maxsize=1)
def get_llm() -> BaseLLM:
    """Return a cached BaseLLM instance, initializing it on the first call."""
    settings = get_settings()
    llm = build_llm(settings)
    if settings.llm_announce:
        get_logger().info(
            "llm_wired",
            provider=settings.llm_provider.value,
            model=settings.llm_model or "(default)",
        )
    return llm


def reset_llm_cache() -> None:
    """Clear the cached LLM client and settings so they rebuild on the next call."""
    get_llm.cache_clear()
    reset_summarizer_cache()
    reset_settings_cache()
    reset_langsmith_client()


@lru_cache(maxsize=1)
def get_semantic_cache() -> BaseSemanticCache | None:
    """Return a cached semantic cache instance, or None when disabled."""
    cache = build_semantic_cache(get_settings())
    if cache is None:
        get_logger().info("semantic_cache_disabled")
    return cache


@lru_cache(maxsize=1)
def get_query_summarizer() -> BaseQuerySummarizer:
    """Return a cached query summarizer wired to the configured small LLM."""
    settings = get_settings()
    return LLMQuerySummarizer(settings, build_llm(settings))


def reset_summarizer_cache() -> None:
    """Clear the cached summarizer and semantic cache."""
    get_query_summarizer.cache_clear()
    get_semantic_cache.cache_clear()


# ---- startup health checks ---------------------------------------------------


async def run_startup_health_checks(settings: AppSettings | None = None) -> dict[str, str]:
    """Check every external dependency the app is configured to use.

    Returns a map ``{component: status}`` where status is ``"ok"`` or a
    short error description, and logs one line per component. Never
    raises: a failing dependency yields a ``"failed: <reason>"`` status
    so callers (app startup, Docker healthcheck, CI smoke tests) can
    decide how to react.

    Checked components:

    * ``llm`` — the configured provider is registered and its API key set;
    * ``embed`` — same for the embedding provider;
    * ``vector_store`` — Qdrant answers and the collection is reachable;
    * ``semantic_cache`` — Redis answers PING (skipped when disabled).
    """
    s = settings or get_settings()
    log = get_logger().bind(component="health_check")
    statuses: dict[str, str] = {}

    def _record(name: str, error: Exception | None) -> None:
        statuses[name] = "ok" if error is None else f"failed: {type(error).__name__}: {error}"
        log_method = log.info if error is None else log.warning
        log_method(
            "health_check",
            component=name,
            status=statuses[name],
        )

    # LLM provider (registry membership + API key are validated by build).
    try:
        build_llm(s)
        _record("llm", None)
    except Exception as error:
        _record("llm", error)

    # Embedding provider.
    try:
        from ...domains.infrastructure.embed.factory import build_embed

        build_embed(s)
        _record("embed", None)
    except Exception as error:
        _record("embed", error)

    # Vector store: real round-trip to the configured backend.
    try:
        from qdrant_client import QdrantClient

        client = QdrantClient(
            url=s.qdrant_url,
            api_key=s.qdrant_api_key.get_secret_value() if s.qdrant_api_key else None,
            timeout=max(s.qdrant_timeout, 5),
        )
        try:
            client.get_collections()
        finally:
            client.close()
        _record("vector_store", None)
    except Exception as error:
        _record("vector_store", error)

    # Semantic cache (optional component).
    try:
        cache = build_semantic_cache(s)
        if cache is None:
            statuses["semantic_cache"] = "disabled"
            log.info("health_check", component="semantic_cache", status="disabled")
        elif await cache.ping():
            statuses["semantic_cache"] = "ok"
            log.info("health_check", component="semantic_cache", status="ok")
        else:
            statuses["semantic_cache"] = "failed: redis did not answer PING"
            log.warning(
                "health_check", component="semantic_cache", status=statuses["semantic_cache"]
            )
    except Exception as error:
        _record("semantic_cache", error)

    # LangSmith observability (optional component; only added to the startup
    # status map when explicitly enabled so existing health-check contracts stay stable).
    if s.langsmith_tracing:
        try:
            client = configure_langsmith(s)
            if client is None:
                statuses["langsmith"] = "failed: LANGSMITH_API_KEY is not configured"
                log.warning("health_check", component="langsmith", status=statuses["langsmith"])
            else:
                statuses["langsmith"] = f"ok (project={s.langsmith_project})"
                log.info("health_check", component="langsmith", status=statuses["langsmith"])
        except Exception as error:
            _record("langsmith", error)

    return statuses
