"""App settings for LLM chat completions loaded from .env."""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import AliasChoices, Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from ..exceptions.base import ConfigError

# config.py is at src/project6_1/core/config/settings.py
# -> parents[3] == project6_1_llm/  (the project root with .env)
BASE_DIR = Path(__file__).resolve().parents[3]
ENV_FILE = BASE_DIR / ".env"

# Written instead of secret values by model_dump()/redacted_dict().
REDACTION_PLACEHOLDER = "***REDACTED***"

# Environments that talk to real infrastructure: localhost service URLs are
# not acceptable defaults there, so startup fails loudly instead.
_PRODUCTION_ENVS = frozenset({"prod", "production", "staging"})
_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "0.0.0.0", "::1"})  # noqa: S104


class _Base(BaseSettings):
    """Base settings class that loads variables from .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        # Accept both the env alias (EMBED_PROVIDER) and the field name
        # (embed_provider) so tests and callers can construct with either.
        populate_by_name=True,
    )


def _is_local_url(url: str) -> bool:
    """True when ``url`` points at localhost / 127.0.0.1."""
    from urllib.parse import urlparse

    try:
        host = (urlparse(url).hostname or "").lower()
    except ValueError:
        return False
    return host in _LOCAL_HOSTS


class LLMProviderEnum(StrEnum):
    """The set of providers the LLM factory can build."""

    FAKE = "fake"
    OPENAI = "openai"
    OPENROUTER = "openrouter"
    GEMINI = "gemini"
    COHERE = "cohere"
    VERCEL = "vercel"


class AppSettings(_Base):
    """All LLM settings and provider credentials."""

    # ---- Deployment environment profile (dev / staging / prod) ----
    # dev keeps localhost defaults for Qdrant/Redis; prod & staging refuse
    # to start on localhost service URLs (see the validator at the bottom).
    app_env: str = Field(default="dev", validation_alias="APP_ENV")
    app_version: str = Field(default="0.1.0", validation_alias="APP_VERSION")

    # ---- Reranker selection ----
    rerank_provider: LLMProviderEnum = Field(
        default=LLMProviderEnum.COHERE, validation_alias="RERANKER_PROVIDER"
    )
    rerank_top_k: int = Field(default=4, validation_alias="RERANK_TOP_K")

    # ------ embed selction ------

    embed_provider: LLMProviderEnum = Field(
        default=LLMProviderEnum.GEMINI, validation_alias="EMBED_PROVIDER"
    )

    # ---- Vector Database Selection ----
    vector_store_provider: str = Field(default="qdrant", validation_alias="VECTOR_STORE_PROVIDER")

    # ---- LLM selection ----
    llm_provider: LLMProviderEnum = Field(
        default=LLMProviderEnum.VERCEL, validation_alias="LLM_PROVIDER"
    )
    llm_model: str = Field(default="gpt-4o-mini", validation_alias="LLM_MODEL")
    llm_temperature: float = Field(default=0.0, validation_alias="LLM_TEMPERATURE")
    llm_max_tokens: int | None = Field(default=None, validation_alias="LLM_MAX_TOKENS")
    llm_timeout: float = Field(default=30.0, validation_alias="LLM_TIMEOUT")
    llm_max_retries: int = Field(default=3, validation_alias="LLM_MAX_RETRIES")
    llm_announce: bool = Field(default=True, validation_alias="LLM_ANNOUNCE")

    # ---- OpenAI ----
    openai_api_key: SecretStr | None = Field(default=None, validation_alias="OPENAI_API_KEY")
    openai_base_url: str = Field(
        default="https://api.openai.com/v1", validation_alias="OPENAI_BASE_URL"
    )
    openai_organization: str | None = Field(default=None, validation_alias="OPENAI_ORGANIZATION")

    # ---- OpenRouter (OpenAI-compatible gateway) ----
    openrouter_api_key: SecretStr | None = Field(
        default=None, validation_alias="OPENROUTER_API_KEY"
    )
    openrouter_base_url: str = Field(
        default="https://openrouter.ai/api/v1", validation_alias="OPENROUTER_BASE_URL"
    )
    openrouter_model: str = Field(default="openai/gpt-4o-mini", validation_alias="OPENROUTER_MODEL")
    openrouter_site_url: str = Field(
        default="https://example.com", validation_alias="OPENROUTER_SITE_URL"
    )
    openrouter_app_name: str = Field(default="project6-1", validation_alias="OPENROUTER_APP_NAME")
    openrouter_embedding_model: str = Field(
        default="openai/text-embedding-3-small",
        validation_alias="OPENROUTER_EMBED_MODEL",
    )

    # ---- Google Gemini ----
    gemini_api_key: SecretStr | None = Field(default=None, validation_alias="GEMINI_API_KEY")
    gemini_model: str = Field(default="gemini-1.5-flash", validation_alias="GEMINI_MODEL")
    gemini_embedding_model: str = Field(
        default="gemini-embedding-001", validation_alias="GEMINI_EMBEDDING_MODEL"
    )

    # ---- Vercel AI Gateway (OpenAI-compatible) ----
    vercel_api_key: SecretStr | None = Field(default=None, validation_alias="VERCEL_API_KEY")
    vercel_base_url: str = Field(
        default="https://ai-gateway.vercel.sh/v1", validation_alias="VERCEL_BASE_URL"
    )
    vercel_model: str = Field(default="openai/gpt-4o-mini", validation_alias="VERCEL_MODEL")
    vercel_embedding_model: str = Field(
        default="text-embedding-3-small", validation_alias="VERCEL_EMBEDDING_MODEL"
    )
    # ----- Cohere -----
    cohere_api_key: SecretStr | None = Field(default=None, validation_alias="COHERE_API_KEY")
    co_api_url: str = Field(default="https://api.cohere.com/v2", validation_alias="CO_API_URL")
    cohere_embed_models: str = Field(
        default="embed-v5.0-fast", validation_alias="COHERE_EMBED_MODELS"
    )
    cohere_rerank_models: str = Field(
        default="rerank-v5.0-fast", validation_alias="COHERE_RERANK_MODELS"
    )

    # ---- Qdrant ----

    # Vector Store
    qdrant_url: str = Field(default="http://localhost:6333", validation_alias="QDRANT_URL")
    qdrant_api_key: SecretStr | None = Field(default=None, validation_alias="QDRANT_API_KEY")
    qdrant_collection_name: str = Field(
        default="rag-knowledge-base", validation_alias="QDRANT_COLLECTION"
    )
    qdrant_vector_size: int = Field(default=1024, validation_alias="QDRANT_DIMENSION")
    # HTTP timeout (seconds) for every Qdrant request. The client library's
    # own default is only 5s, which is too small for large upserts to a
    # remote (cloud) cluster — hence a much larger default here.
    qdrant_timeout: int = Field(default=60, validation_alias="QDRANT_TIMEOUT")

    # Hybrid Search
    use_hybrid_search: bool = Field(default=True, validation_alias="USE_HYBRID_SEARCH")
    hybrid_fetch_k: int = Field(default=20, validation_alias="HYBRID_FETCH_K")

    # ---- Pinecone (alternative) ----
    pinecone_api_key: SecretStr | None = Field(default=None, validation_alias="PINECONE_API_KEY")
    pinecone_index_name: str = Field(
        default="rag-knowledge-base", validation_alias="PINECONE_INDEX_NAME"
    )

    # ---- Ingestion (upload / load / split) ----
    ingest_upload_dir: str = Field(default="uploads", validation_alias="INGEST_UPLOAD_DIR")
    ingest_max_file_mb: int = Field(default=100, validation_alias="INGEST_MAX_FILE_MB")
    ingest_chunk_size: int = Field(default=1200, validation_alias="INGEST_CHUNK_SIZE")
    ingest_chunk_overlap: int = Field(default=200, validation_alias="INGEST_CHUNK_OVERLAP")
    ingest_enable_ocr: bool = Field(default=True, validation_alias="INGEST_ENABLE_OCR")
    ingest_ocr_language: str = Field(default="eng", validation_alias="INGEST_OCR_LANGUAGE")
    ingest_ocr_dpi: int = Field(default=200, validation_alias="INGEST_OCR_DPI")
    ingest_pdf_extract_images: bool = Field(
        default=True, validation_alias="INGEST_PDF_EXTRACT_IMAGES"
    )
    # Chunks embedded per vector-store upsert round. Tune for your
    # provider's rate limits and the vector store's max request size.
    ingest_batch_size: int = Field(default=16, validation_alias="INGEST_BATCH_SIZE", gt=0)

    # ---- Semantic cache (Redis / Redis Cloud) ----
    cache_enabled: bool = Field(default=True, validation_alias="CACHE_ENABLED")
    cache_provider: str = Field(default="redis", validation_alias="CACHE_PROVIDER")
    redis_url: str = Field(default="redis://localhost:6379/0", validation_alias="REDIS_URL")
    cache_namespace: str = Field(default="semcache", validation_alias="CACHE_NAMESPACE")
    cache_ttl_seconds: int = Field(default=3600, validation_alias="CACHE_TTL_SECONDS")
    cache_similarity_threshold: float = Field(
        default=0.92, validation_alias="CACHE_SIMILARITY_THRESHOLD"
    )
    cache_max_entries_per_scope: int = Field(
        default=128, validation_alias="CACHE_MAX_ENTRIES_PER_SCOPE"
    )
    # Upper bound on keys examined per cache lookup when RediSearch is not
    # available and the fallback SCAN path is used (prevents unbounded O(n)
    # scans and memory exhaustion on large scopes).
    cache_max_scan_keys: int = Field(default=256, validation_alias="CACHE_MAX_SCAN_KEYS")
    # Use RediSearch KNN vector search for lookups when the module is
    # available; otherwise fall back to a bounded scan (see above).
    cache_use_redis_search: bool = Field(default=True, validation_alias="CACHE_USE_REDIS_SEARCH")

    # ---- Embedding cache (reuse embeddings for repeated text) ----
    embed_cache_enabled: bool = Field(default=True, validation_alias="EMBED_CACHE_ENABLED")
    embed_cache_size: int = Field(default=512, validation_alias="EMBED_CACHE_SIZE", gt=0)

    # ---- Metadata filtering ----
    # Comma-separated allowlist of payload fields callers may filter on.
    metadata_filter_fields: str = Field(
        default="source,file_type,kind,page", validation_alias="METADATA_FILTER_FIELDS"
    )

    # ---- Query summarizer (small LLM that condenses long queries) ----
    query_summarizer_enabled: bool = Field(
        default=False, validation_alias="QUERY_SUMMARIZER_ENABLED"
    )
    summarizer_model: str = Field(
        default="", validation_alias="SUMMARIZER_MODEL"
    )  # empty = reuse LLM_MODEL
    summarizer_max_tokens: int = Field(default=120, validation_alias="SUMMARIZER_MAX_TOKENS")
    summarizer_min_query_words: int = Field(
        default=12, validation_alias="SUMMARIZER_MIN_QUERY_WORDS"
    )
    summarizer_max_words: int = Field(default=30, validation_alias="SUMMARIZER_MAX_WORDS")

    # ---- GitHub MCP Q&A agent (domains/infrastructure/mcp_github) ----
    # Drives scripts/github_chat.py. GITHUB_PAT must be a *dedicated*
    # fine-grained token scoped to public repos with Contents read-only —
    # it is the floor every other guard stands on.
    github_pat: SecretStr | None = Field(default=None, validation_alias="GITHUB_PAT")
    github_mcp_url: str = Field(
        default="https://api.githubcopilot.com/mcp/", validation_alias="GITHUB_MCP_URL"
    )
    # Toolsets the server may load; `actions` is deliberately excluded
    # (workflow logs can embed secrets, and a Q&A bot has no use for them).
    github_mcp_toolsets: str = Field(
        default="context,repos,issues,pull_requests", validation_alias="GITHUB_MCP_TOOLSETS"
    )
    # Server-side kill switch: when true, the server itself refuses to
    # expose mutating tools, before any of our code runs.
    github_mcp_readonly: bool = Field(default=True, validation_alias="GITHUB_MCP_READONLY")
    # Comma-separated GitHub accounts the agent may touch (first = the
    # profile shown to visitors). Empty falls back to imranshahadat.
    github_owner_allowlist: str = Field(
        default="imranshahadat", validation_alias="GITHUB_OWNER_ALLOWLIST"
    )
    # Optional comma-separated repo pin; empty = all of the owner's repos.
    github_repo_allowlist: str = Field(default="", validation_alias="GITHUB_REPO_ALLOWLIST")
    github_agent_model: str = Field(
        default="gemini-1.5-flash", validation_alias="GITHUB_AGENT_MODEL"
    )
    # Public mode = visitor-facing: prompt scanner is strict, write tools are
    # denied outright, every search is re-scoped to the owner's account.
    mcp_public_mode: bool = Field(default=True, validation_alias="MCP_PUBLIC_MODE")

    # ---- LangSmith Observability & Tracing (core/observability) ----
    # Accepts both canonical LANGSMITH_* and legacy LANGCHAIN_* env vars.
    # Disabled by default so local runs and tests emit zero network traffic.
    langsmith_tracing: bool = Field(
        default=False,
        validation_alias=AliasChoices("LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2"),
    )
    langsmith_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("LANGSMITH_API_KEY", "LANGCHAIN_API_KEY"),
    )
    langsmith_endpoint: str = Field(
        default="https://api.smith.langchain.com",
        validation_alias=AliasChoices("LANGSMITH_ENDPOINT", "LANGCHAIN_ENDPOINT"),
    )
    langsmith_project: str = Field(
        default="project6-1-rag",
        validation_alias=AliasChoices("LANGSMITH_PROJECT", "LANGCHAIN_PROJECT"),
    )
    langsmith_workspace_id: str | None = Field(
        default=None,
        validation_alias="LANGSMITH_WORKSPACE_ID",
    )
    langsmith_sampling_rate: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        validation_alias="LANGSMITH_SAMPLING_RATE",
    )
    langsmith_redact_pii: bool = Field(
        default=True,
        validation_alias="LANGSMITH_REDACT_PII",
    )
    langsmith_hide_inputs: bool = Field(
        default=False,
        validation_alias="LANGSMITH_HIDE_INPUTS",
    )
    langsmith_hide_outputs: bool = Field(
        default=False,
        validation_alias="LANGSMITH_HIDE_OUTPUTS",
    )
    langsmith_prompt_repo: str = Field(
        default="",
        validation_alias="LANGSMITH_PROMPT_REPO",
    )
    langsmith_default_tags: str = Field(
        default="",
        validation_alias="LANGSMITH_DEFAULT_TAGS",
    )

    # ---- FastAPI Web Server (api/) ----
    api_host: str = Field(default="0.0.0.0", validation_alias="API_HOST")  # noqa: S104
    api_port: int = Field(default=8000, ge=1, le=65535, validation_alias="API_PORT")
    cors_origins: str = Field(
        default="http://localhost:8000,http://127.0.0.1:8000,http://localhost:3000,http://localhost:5173",
        validation_alias="CORS_ORIGINS",
    )

    @property
    def cors_origin_list(self) -> list[str]:
        """Parsed CORS allowlist for the FastAPI web layer."""
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def langsmith_enabled(self) -> bool:
        """True when LangSmith tracing is toggled on AND an API key is provided."""
        return bool(
            self.langsmith_tracing
            and self.langsmith_api_key is not None
            and self.langsmith_api_key.get_secret_value().strip()
        )

    @property
    def langsmith_tags(self) -> tuple[str, ...]:
        """Parsed default LangSmith tags from ``LANGSMITH_DEFAULT_TAGS``."""
        return tuple(tag.strip() for tag in self.langsmith_default_tags.split(",") if tag.strip())

    @property
    def github_owner_allowlist_entries(self) -> tuple[str, ...]:
        """Parsed owner allowlist, in order (first entry is the profile owner)."""
        return tuple(
            entry.strip() for entry in self.github_owner_allowlist.split(",") if entry.strip()
        )

    @property
    def github_repo_allowlist_entries(self) -> tuple[str, ...] | None:
        """Parsed repo pin, or None when unset (meaning: all own repos)."""
        if not self.github_repo_allowlist.strip():
            return None
        return tuple(
            entry.strip() for entry in self.github_repo_allowlist.split(",") if entry.strip()
        )

    @property
    def allowed_metadata_filter_fields(self) -> frozenset[str]:
        """Return the parsed metadata filter allowlist (empty set = filtering off)."""
        return frozenset(
            field.strip() for field in self.metadata_filter_fields.split(",") if field.strip()
        )

    def model_dump(self, **kwargs: Any) -> dict[str, Any]:
        """Dump settings with every secret field masked by default.

        pydantic hides ``SecretStr`` in ``repr()``, but the natural
        debugging calls are not safe without this override:
        ``log.debug(settings.model_dump())`` or
        ``model_dump(mode="json")`` would hand raw credentials to log
        aggregators. Callers that genuinely need the values (a provider
        adapter reading a single key) ask explicitly with
        ``expose_secrets=True``.
        """
        expose_secrets = bool(kwargs.pop("expose_secrets", False))
        data = super().model_dump(**kwargs)
        if expose_secrets:
            return data
        for field_name in type(self).model_fields:
            if isinstance(data.get(field_name), SecretStr):
                data[field_name] = REDACTION_PLACEHOLDER
        return data

    def redacted_dict(self) -> dict[str, Any]:
        """Explicit alias for a secret-masked dump (same as ``model_dump()``)."""
        return self.model_dump()

    @model_validator(mode="after")
    def _check_production_service_urls(self) -> AppSettings:
        """Refuse localhost service defaults when running against real infra.

        ``dev`` keeps the convenient localhost defaults for Qdrant and
        Redis. In ``prod``/``production``/``staging`` those defaults would
        silently point the app at services that are not there (or worse,
        at a developer's laptop), so startup fails with a clear message
        instead.
        """
        if self.app_env.lower() not in _PRODUCTION_ENVS:
            return self

        offenders: list[str] = []
        if _is_local_url(self.qdrant_url):
            offenders.append(f"QDRANT_URL={self.qdrant_url!r}")
        if _is_local_url(self.redis_url):
            offenders.append(f"REDIS_URL={self.redis_url!r}")
        if offenders:
            raise ConfigError(
                f"APP_ENV={self.app_env!r} requires real service URLs; "
                f"still using localhost defaults for: {', '.join(offenders)}. "
                f"Set them in .env (or unset APP_ENV for local development)."
            )
        return self


# Module-level settings cache. Unlike the previous @lru_cache, this checks
# the .env file's mtime so runtime edits to .env take effect on the next
# get_settings() call instead of requiring a process restart.
_settings_cache: AppSettings | None = None
_settings_env_mtime: float | None = None


def _env_file_mtime() -> float | None:
    """Return the mtime of the .env file pydantic-settings actually reads.

    ``model_config`` points at a cwd-relative ``.env``; the project-root
    ``ENV_FILE`` is the fallback so a root .env is still watched when the
    app is started from its own directory (the normal case, where both
    paths are the same file).
    """
    for candidate in (Path(".env"), ENV_FILE):
        try:
            return candidate.stat().st_mtime
        except OSError:
            continue
    return None


def get_settings() -> AppSettings:
    """Return a cached :class:`AppSettings`, rebuilt when the .env file changes.

    A plain ``@lru_cache`` kept stale values forever: updating ``.env`` at
    runtime (the usual way to rotate keys or retune limits without a
    redeploy) never took effect. Now each call stats the .env file (cheap)
    and reloads when its mtime changed.

    Changes to ``os.environ`` at runtime are not watched — call
    :func:`reset_settings_cache` after mutating the process environment.
    """
    global _settings_cache, _settings_env_mtime
    mtime = _env_file_mtime()
    if _settings_cache is None or mtime != _settings_env_mtime:
        _settings_cache = AppSettings()
        _settings_env_mtime = mtime
    return _settings_cache


def reset_settings_cache() -> None:
    """Drop the cached settings so the next get_settings() re-reads everything.

    Used by tests that mutate the environment and by code that changes
    ``os.environ`` (or the .env file contents) at runtime.
    """
    global _settings_cache, _settings_env_mtime
    _settings_cache = None
    _settings_env_mtime = None
