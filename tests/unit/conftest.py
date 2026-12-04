"""Unit-test-only configuration: no shell config leakage."""

from __future__ import annotations

import pytest

# Config knobs that must not leak from the developer's shell into unit tests.
# API keys are deliberately NOT stripped so integration tests can still use
# real credentials from the environment.
_ISOLATED_ENV_VARS: tuple[str, ...] = (
    "APP_ENV",
    "LLM_PROVIDER",
    "LLM_MODEL",
    "LLM_TEMPERATURE",
    "LLM_MAX_TOKENS",
    "LLM_TIMEOUT",
    "LLM_MAX_RETRIES",
    "LLM_ANNOUNCE",
    "EMBED_PROVIDER",
    "RERANKER_PROVIDER",
    "RERANK_TOP_K",
    "VECTOR_STORE_PROVIDER",
    "QDRANT_URL",
    "QDRANT_COLLECTION",
    "QDRANT_DIMENSION",
    "QDRANT_TIMEOUT",
    "USE_HYBRID_SEARCH",
    "HYBRID_FETCH_K",
    "REDIS_URL",
    "CACHE_ENABLED",
    "CACHE_PROVIDER",
    "CACHE_NAMESPACE",
    "CACHE_TTL_SECONDS",
    "CACHE_SIMILARITY_THRESHOLD",
    "CACHE_MAX_ENTRIES_PER_SCOPE",
    "CACHE_MAX_SCAN_KEYS",
    "CACHE_USE_REDIS_SEARCH",
    "EMBED_CACHE_ENABLED",
    "EMBED_CACHE_SIZE",
    "INGEST_ENABLE_OCR",
    "INGEST_OCR_LANGUAGE",
    "INGEST_OCR_DPI",
    "INGEST_PDF_EXTRACT_IMAGES",
    "QUERY_SUMMARIZER_ENABLED",
    "SUMMARIZER_MODEL",
    "SUMMARIZER_MAX_TOKENS",
    "SUMMARIZER_MIN_QUERY_WORDS",
    "SUMMARIZER_MAX_WORDS",
    "APP_VERSION",
    "LANGSMITH_TRACING",
    "LANGCHAIN_TRACING_V2",
    "LANGSMITH_API_KEY",
    "LANGCHAIN_API_KEY",
    "LANGSMITH_ENDPOINT",
    "LANGCHAIN_ENDPOINT",
    "LANGSMITH_PROJECT",
    "LANGCHAIN_PROJECT",
    "LANGSMITH_WORKSPACE_ID",
    "LANGSMITH_SAMPLING_RATE",
    "LANGSMITH_REDACT_PII",
    "LANGSMITH_HIDE_INPUTS",
    "LANGSMITH_HIDE_OUTPUTS",
    "LANGSMITH_PROMPT_REPO",
    "LANGSMITH_DEFAULT_TAGS",
    "API_HOST",
    "API_PORT",
    "CORS_ORIGINS",
)


@pytest.fixture(autouse=True)
def _isolate_config_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Delete app-config env vars so unit tests see code defaults."""
    for var in _ISOLATED_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
