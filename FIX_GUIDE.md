# llm-fabric — Fix Guide (code → file map)

This guide maps every fix to **the file it belongs in**, with the exact final code, so you can apply fixes by copy-paste. The code is identical to what ships in `llm-fabric-fixed.zip` — nothing was changed, only organized per file. Files marked **NEW FILE** did not exist before.

**How to apply a fix**: open the file path below in your repo, replace the whole file content with the code block (unless the note says otherwise), then run `pytest tests -q`.

Quick verify once everything is applied:

```bash
pytest tests -q          # 155 passed
ruff check src tests      # all checks passed
python -m project6_1      # startup health checks
```


## 1. Configuration & environment


### `src/project6_1/core/config/settings.py`

- **Issues:** 1 (P0), 16 (P1), 19 (P1), + settings for 6, 10, 23
- **What's in this file:** New settings: APP_ENV profile validator, INGEST_BATCH_SIZE, CACHE_MAX_SCAN_KEYS / CACHE_USE_REDIS_SEARCH, EMBED_CACHE_* ; populate_by_name so fields accept both alias and name.

```python
"""App settings for LLM chat completions loaded from .env."""

from __future__ import annotations

from enum import StrEnum
from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from ..exceptions.base import ConfigError

# config.py is at src/project6_1/core/config/settings.py
# -> parents[3] == project6_1_llm/  (the project root with .env)
BASE_DIR = Path(__file__).resolve().parents[3]
ENV_FILE = BASE_DIR / ".env"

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

    # ---- Reranker selection ----
    rerank_provider: LLMProviderEnum = Field(
        default=LLMProviderEnum.COHERE, validation_alias="RERANKER_PROVIDER"
    )
    rerank_top_k: int = Field(default=4, validation_alias="RERANK_TOP_K")

    # ------ embed selction ------

    embed_provider: LLMProviderEnum = Field(
        default=LLMProviderEnum.VERCEL, validation_alias="EMBED_PROVIDER"
    )

    # ---- Vector Database Selection ----
    vector_store_provider: str = Field(default="qdrant", validation_alias="VECTOR_STORE_PROVIDER")

    # ---- LLM selection ----
    llm_provider: LLMProviderEnum = Field(
        default=LLMProviderEnum.GEMINI, validation_alias="LLM_PROVIDER"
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

    @property
    def allowed_metadata_filter_fields(self) -> frozenset[str]:
        """Return the parsed metadata filter allowlist (empty set = filtering off)."""
        return frozenset(
            field.strip() for field in self.metadata_filter_fields.split(",") if field.strip()
        )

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


@lru_cache(maxsize=1)
def get_settings() -> AppSettings:
    """Return a cached :class:`AppSettings` instance."""
    return AppSettings()


def reset_settings_cache() -> None:
    """Drop the cached :class:`AppSettings`. Used by tests that mutate the env."""
    get_settings.cache_clear()
```

### `example.env`

- **Issues:** 1 (P0), 5 (P0), 27 (P2)
- **What's in this file:** Rewritten 1:1 against settings.py aliases; every secret is a your-key-here placeholder; DATABASE_URL moved to a documented docker-compose substitution pattern.

```bash
# example.env — copy to `.env` and fill in your own values.
# Every variable below matches an AppSettings field in
# src/project6_1/core/config/settings.py (aliases included).
# NOTE: This file contains ONLY placeholders — never put real keys here.

# ---- Deployment environment profile -------------------------------------------
# dev = localhost defaults allowed | staging / prod = real service URLs required
APP_ENV="dev"

# ---- Active LLM & Embedding Selection ------------------------------------------
# LLM/embed providers: fake | openai | openrouter | gemini | cohere | vercel
LLM_PROVIDER="vercel"
LLM_MODEL="openai/gpt-4o-mini"
LLM_TEMPERATURE=0.7
LLM_MAX_TOKENS=3000
LLM_TIMEOUT=30.0
LLM_MAX_RETRIES=3
LLM_ANNOUNCE=true

EMBED_PROVIDER="vercel"
VECTOR_STORE_PROVIDER="qdrant"

# ---- Google Gemini --------------------------------------------------------------
GEMINI_API_KEY="your-key-here"
GEMINI_MODEL="gemini-1.5-flash"
GEMINI_EMBEDDING_MODEL="gemini-embedding-001"

# ---- OpenAI ---------------------------------------------------------------------
OPENAI_API_KEY="your-key-here"
OPENAI_BASE_URL="https://api.openai.com/v1"
OPENAI_ORGANIZATION=""

# ---- OpenRouter (OpenAI-compatible gateway) --------------------------------------
OPENROUTER_API_KEY="your-key-here"
OPENROUTER_BASE_URL="https://openrouter.ai/api/v1"
OPENROUTER_MODEL="openai/gpt-4o-mini"
OPENROUTER_SITE_URL="https://example.com"
OPENROUTER_APP_NAME="project6-1"
OPENROUTER_EMBED_MODEL="openai/text-embedding-3-small"

# ---- Vercel AI Gateway ------------------------------------------------------------
VERCEL_API_KEY="your-key-here"
VERCEL_BASE_URL="https://ai-gateway.vercel.sh/v1"
VERCEL_MODEL="openai/gpt-4o-mini"
VERCEL_EMBEDDING_MODEL="text-embedding-3-small"

# ---- Cohere -----------------------------------------------------------------------
COHERE_API_KEY="your-key-here"
CO_API_URL="https://api.cohere.com/v2"
COHERE_EMBED_MODELS="embed-v5.0-fast"
COHERE_RERANK_MODELS="rerank-v5.0-fast"

# ---- Reranker ----------------------------------------------------------------------
RERANKER_PROVIDER="cohere"
RERANK_TOP_K=4

# ---- Qdrant Vector Database ---------------------------------------------------------
QDRANT_URL="http://localhost:6333"
QDRANT_API_KEY="your-key-here"
QDRANT_COLLECTION="rag-knowledge-base"
QDRANT_DIMENSION=1024
QDRANT_TIMEOUT=60

# ---- Hybrid Search -------------------------------------------------------------------
USE_HYBRID_SEARCH=true
HYBRID_FETCH_K=20

# ---- Pinecone (alternative vector store) ---------------------------------------------
PINECONE_API_KEY="your-key-here"
PINECONE_INDEX_NAME="rag-knowledge-base"

# ---- Ingestion (upload / load / split / index) ----------------------------------------
INGEST_UPLOAD_DIR="uploads"
INGEST_MAX_FILE_MB=100
INGEST_CHUNK_SIZE=1200
INGEST_CHUNK_OVERLAP=200
# OCR of image-only PDF pages (requires the `tesseract` binary on PATH)
INGEST_ENABLE_OCR=true
INGEST_OCR_LANGUAGE="eng"
INGEST_OCR_DPI=200
INGEST_PDF_EXTRACT_IMAGES=true
# Chunks embedded per vector-store upsert round
INGEST_BATCH_SIZE=16

# ---- Metadata Filtering ---------------------------------------------------------------
# Comma-separated allowlist of payload fields that may be filtered on.
METADATA_FILTER_FIELDS="source,file_type,kind,page"

# ---- Semantic Cache (Redis / Redis Cloud) ----------------------------------------------
# Local: redis://localhost:6379/0  |  Redis Cloud: rediss://default:<password>@<host>:<port>
CACHE_ENABLED=true
CACHE_PROVIDER="redis"
REDIS_URL="redis://localhost:6379/0"
CACHE_NAMESPACE="semcache"
CACHE_TTL_SECONDS=3600
CACHE_SIMILARITY_THRESHOLD=0.92
CACHE_MAX_ENTRIES_PER_SCOPE=128
# Lookup safety limits: RediSearch KNN when available, else a bounded SCAN.
CACHE_USE_REDIS_SEARCH=true
CACHE_MAX_SCAN_KEYS=256

# ---- Embedding cache (avoid re-embedding identical text) --------------------------------
EMBED_CACHE_ENABLED=true
EMBED_CACHE_SIZE=512

# ---- Query Summarizer (small LLM, saves tokens on long queries) --------------------------
QUERY_SUMMARIZER_ENABLED=false
# Empty = reuse LLM_MODEL; set a cheap model here, e.g. "gemini-1.5-flash-8b"
SUMMARIZER_MODEL=""
SUMMARIZER_MAX_TOKENS=120
SUMMARIZER_MIN_QUERY_WORDS=12
SUMMARIZER_MAX_WORDS=30

# ---- Optional: external PostgreSQL (not consumed by settings.py yet) ---------------------
# If your deployment tool (e.g. docker-compose) needs the URL, pass it as a
# variable instead of committing credentials — docker-compose resolves
# ${DATABASE_URL} from your shell/secret store at runtime:
# DATABASE_URL=${DATABASE_URL:?set DATABASE_URL in your environment}
# DB_ECHO=false
# DB_POOL_SIZE=5
# DB_MAX_OVERFLOW=5
```

## 2. Exceptions


### `src/project6_1/core/exceptions/vector_store.py`

- **Issues:** 4 (P0)
- **What's in this file:** New VectorStoreProviderError used by the vector-store factory.

```python
"""Vector store error hierarchy: collection, upsert and search failures."""

from __future__ import annotations

from .base import AppError


class VectorStoreError(AppError):
    """Base error for vector store operations."""


class VectorStoreProviderError(VectorStoreError):
    """Raised when .env asks for a vector store provider that isn't wired in the registry."""


class EmbeddingDimensionMismatchError(VectorStoreError):
    """An embedding's dimension does not match the vector store collection."""
```

### `src/project6_1/core/exceptions/ingestion.py`

- **Issues:** 7 (P0)
- **What's in this file:** New IndexingError raised when indexing fails after a rollback.

```python
"""Ingestion error hierarchy: upload staging, loading and splitting failures."""

from __future__ import annotations

from .base import AppError


class IngestionError(AppError):
    """Base error for the document ingestion pipeline."""


class UnsupportedFileTypeError(IngestionError):
    """The uploaded file has an extension no registered loader handles."""


class FileTooLargeError(IngestionError):
    """The uploaded file exceeds the configured size limit."""


class UploadStagingError(IngestionError):
    """A file could not be staged (missing, unreadable, download failed)."""


class DocumentLoadError(IngestionError):
    """A staged file exists but could not be parsed by its loader."""


class IndexingError(IngestionError):
    """Embedding or vector-store indexing failed during ingestion."""
```

## 3. LLM providers


### `src/project6_1/domains/infrastructure/llm/factory.py`

- **Issues:** 2 (P0), 18 (P1)
- **What's in this file:** LLM_REGISTRY now covers every LLMProviderEnum value; commented-out code removed; cohere added to API_KEY_REQUIREMENTS.

```python
"""Factory for creating LLM provider instances based on application settings."""

from __future__ import annotations

from ....core.config.settings import AppSettings, get_settings
from ....core.exceptions.llm import LLMProviderError
from ...interfaces.llm.base import BaseLLM
from .builder import build_provider
from .cohere_chat import CohereLLM
from .fake_chat import FakeLLM
from .gemini_chat import GeminiChatModel
from .openai_chat import OpenAILLM
from .openrouter_chat import OpenRouterLLM
from .vercel_chat import VercelRouterLLM

# Provider name -> adapter class. Keys MUST cover every literal in
# :class:`LLMProviderEnum` so the config can never ask for a provider we
# can't build.
LLM_REGISTRY: dict[str, type[BaseLLM]] = {
    "fake": FakeLLM,
    "openai": OpenAILLM,
    "openrouter": OpenRouterLLM,
    "gemini": GeminiChatModel,
    "cohere": CohereLLM,
    "vercel": VercelRouterLLM,
}

# Provider name -> dotted path into AppSettings for the required API key.
# Providers that need NO key (e.g. the fake adapter) are absent from this map.
API_KEY_REQUIREMENTS: dict[str, str] = {
    "openai": "openai_api_key",
    "openrouter": "openrouter_api_key",
    "gemini": "gemini_api_key",
    "vercel": "vercel_api_key",
    "cohere": "cohere_api_key",
}


def build_llm(settings: AppSettings | None = None) -> BaseLLM:
    """Create and return the configured LLM provider instance."""
    s = settings or get_settings()
    provider = s.llm_provider.value.lower()
    return build_provider(
        registry=LLM_REGISTRY,
        provider=provider,
        kind="LLM",
        api_key_path=API_KEY_REQUIREMENTS.get(provider),
        error=LLMProviderError,
        settings=s,
    )


def available_providers() -> tuple[str, ...]:
    """Return a tuple of all registered LLM provider names."""
    return tuple(LLM_REGISTRY.keys())
```

### `src/project6_1/domains/infrastructure/llm/builder.py`

- **Issues:** 24 (P2)
- **What's in this file:** Registry typed Callable[[Any], T] — type: ignore removed.

```python
"""Helper to look up, validate API keys for, and instantiate provider adapters."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, TypeVar

from ....core.exceptions.base import APIKeyMissingError

T = TypeVar("T")


def _resolve_attr(obj: Any, dotted: str) -> Any:
    """Safely access a nested attribute using a dot-separated path (e.g., 'vercel.api_key')."""
    cur: Any = obj
    for part in dotted.split("."):
        if cur is None:
            return None
        cur = getattr(cur, part, None)
    return cur


def build_provider[T](
    *,
    registry: dict[str, Callable[[Any], T]],
    provider: str,
    kind: str,
    api_key_path: str | None,
    error: type[Exception],
    settings: Any,
) -> T:
    """Find a provider class in the registry, verify its API key if needed, and return an instance."""
    if provider not in registry:
        raise error(f"unknown {kind} provider {provider!r}; known: {sorted(registry)}")

    if api_key_path is not None:
        secret = _resolve_attr(settings, api_key_path)
        value = secret.get_secret_value() if secret else None
        if not value:
            raise APIKeyMissingError(
                f"{kind} provider {provider!r} requires an API key at "
                f"settings.{api_key_path} — set it in .env"
            )

    adapter_factory = registry[provider]
    return adapter_factory(settings)
```

### `src/project6_1/domains/infrastructure/llm/openai_chat.py`

- **Issues:** 2 (P0)
- **What's in this file:** NEW FILE — OpenAI adapter.

```python
"""OpenAI chat adapter — direct OpenAI API built on LangChain."""

from __future__ import annotations

from ....core.exceptions.llm import LLMError
from ...interfaces.llm.base import Message
from ..shared.langchain_messages import (
    convert_message_to_langchain,
    extract_text_from_content,
)
from .base import BaseLangChainLLM


class OpenAILLM(BaseLangChainLLM):
    """Adapter that calls the OpenAI chat API directly."""

    PROVIDER = "openai"
    DEFAULT_MODEL = "gpt-4o-mini"

    def _get_configured_model_name(self) -> str:
        """Return the OpenAI model name from settings, or use the default."""
        return self._settings.llm_model or self.DEFAULT_MODEL

    def _generate(self, messages: list[Message]) -> str:
        """Send chat messages to OpenAI and return the text reply."""
        # ChatOpenAI.api_key is typed as SecretStr | None — pass it directly,
        # do NOT unwrap to str (that's only needed for the Gemini SDK).
        secret = self._settings.openai_api_key

        try:
            from langchain_openai import ChatOpenAI
        except ImportError as err:  # pragma: no cover
            raise LLMError(
                "langchain-openai is not installed; run `uv sync --extra openai`",
                provider=self.PROVIDER,
            ) from err

        langchain_messages = [convert_message_to_langchain(msg) for msg in messages]

        # Pass max_tokens via model_kwargs — Pylance's stub for ChatOpenAI
        # doesn't expose max_tokens as a direct param in strict mode.
        model_kwargs: dict[str, int] = {}
        if self._settings.llm_max_tokens is not None:
            model_kwargs["max_tokens"] = self._settings.llm_max_tokens

        try:
            client = ChatOpenAI(
                model=self._model_name,
                api_key=secret,
                base_url=self._settings.openai_base_url,
                organization=self._settings.openai_organization or None,
                temperature=self._settings.llm_temperature,
                timeout=self._settings.llm_timeout,
                model_kwargs=model_kwargs,
            )
            response = client.invoke(langchain_messages)
        except Exception as err:
            # One line — picks LLMAuthError / LLMRateLimitError / etc. automatically.
            raise LLMError.from_provider_error(err, provider=self.PROVIDER) from err

        return extract_text_from_content(
            response.content,
            provider_name=self.PROVIDER,
        )
```

### `src/project6_1/domains/infrastructure/llm/cohere_chat.py`

- **Issues:** 2 (P0)
- **What's in this file:** NEW FILE — Cohere adapter.

```python
"""Cohere chat adapter — Cohere chat API built on LangChain."""

from __future__ import annotations

from ....core.exceptions.llm import LLMError
from ...interfaces.llm.base import Message
from ..shared.langchain_messages import (
    convert_message_to_langchain,
    extract_text_from_content,
)
from .base import BaseLangChainLLM


class CohereLLM(BaseLangChainLLM):
    """Adapter that calls the Cohere chat API."""

    PROVIDER = "cohere"
    DEFAULT_MODEL = "command-r-plus"

    def _get_configured_model_name(self) -> str:
        """Return the Cohere model name from settings, or use the default.

        Cohere keeps its models in ``cohere_*`` settings; the LLM model
        rides on ``llm_model`` when the caller sets one explicitly.
        """
        return self._settings.llm_model or self.DEFAULT_MODEL

    def _generate(self, messages: list[Message]) -> str:
        """Send chat messages to Cohere and return the text reply."""
        try:
            from langchain_cohere import ChatCohere
        except ImportError as err:  # pragma: no cover
            raise LLMError(
                "langchain-cohere is not installed; run `uv sync --extra cohere`",
                provider=self.PROVIDER,
            ) from err

        langchain_messages = [convert_message_to_langchain(msg) for msg in messages]

        try:
            client = ChatCohere(
                model=self._model_name,
                cohere_api_url=self._settings.co_api_url,
                temperature=self._settings.llm_temperature,
                timeout=self._settings.llm_timeout,
                max_tokens=self._settings.llm_max_tokens,
            )
            response = client.invoke(langchain_messages)
        except Exception as err:
            # One line — picks LLMAuthError / LLMRateLimitError / etc. automatically.
            raise LLMError.from_provider_error(err, provider=self.PROVIDER) from err

        return extract_text_from_content(
            response.content,
            provider_name=self.PROVIDER,
        )
```

### `src/project6_1/domains/infrastructure/llm/fake_chat.py`

- **Issues:** 2 (P0)
- **What's in this file:** NEW FILE — offline test adapter (no key, no network).

```python
"""Fake chat adapter — deterministic offline LLM for tests and local dev.

Requires no API key and no network. The reply echoes the last user
message so tests can assert exactly what was sent.
"""

from __future__ import annotations

from ....core.config.settings import AppSettings
from ...interfaces.llm.base import BaseLLM, Message


class FakeLLM(BaseLLM):
    """Deterministic stand-in LLM: no network, no credentials, no retries."""

    PROVIDER = "fake"

    def __init__(self, settings: AppSettings | None = None) -> None:
        # Accepts (and ignores) settings so the factory can build it like
        # every other adapter.
        self._settings = settings

    async def generate(self, messages: list[Message]) -> str:
        """Return a fixed reply that echoes the last user message."""
        last_user = next(
            (m["content"] for m in reversed(messages) if m.get("role") == "user"),
            "",
        )
        return f"[fake:{self.PROVIDER}] {last_user}"
```

## 4. Embed providers


### `src/project6_1/domains/infrastructure/embed/factory.py`

- **Issues:** 3 (P0), 23 (P2)
- **What's in this file:** Pre-check that the configured provider exists in EMBED_REGISTRY; wraps the adapter in CachedEmbed when enabled.

```python
"""Factory for creating embedding provider instances based on application settings."""

from __future__ import annotations

from collections.abc import Callable

from ....core.config.settings import AppSettings, get_settings
from ....core.exceptions.llm import LLMProviderError
from ...interfaces.embed.base import BaseEmbed
from .builder import build_provider_adapter
from .cohere_embed import CohereEmbeddingModel
from .gemini_embed import GeminiEmbeddingModel
from .openrouter_embed import OpenRouterEmbeddingModel
from .vercel_embed import VercelEmbeddingModel

# Provider name -> adapter class. Keys MUST cover every literal in
# the embedding provider enum so the config can never ask for a provider we
# can't build.
EMBED_REGISTRY: dict[str, Callable[[AppSettings], BaseEmbed]] = {
    "gemini": GeminiEmbeddingModel,
    "vercel": VercelEmbeddingModel,
    "cohere": CohereEmbeddingModel,
    "openrouter": OpenRouterEmbeddingModel,
}

# Provider name -> dotted path into AppSettings for the required API key.
# Providers that need NO key are absent from this map.
EMBED_API_KEY_REQUIREMENTS: dict[str, str] = {
    "gemini": "gemini_api_key",
    "vercel": "vercel_api_key",
    "cohere": "cohere_api_key",
    "openrouter": "openrouter_api_key",
}


def build_embed(settings: AppSettings | None = None) -> BaseEmbed:
    """Create and return the configured embedding provider instance.

    Validates up front that the configured provider actually exists in
    :data:`EMBED_REGISTRY` — the LLM provider enum also contains chat-only
    providers (``fake``, ``openai``) that cannot embed, so the check
    produces a precise error instead of a generic "unknown provider".
    """
    s = settings or get_settings()
    provider = s.embed_provider.value.lower()

    if provider not in EMBED_REGISTRY:
        raise LLMProviderError(
            f"embed provider {provider!r} is not registered; "
            f"supported embedding providers: {sorted(EMBED_REGISTRY)}. "
            f"Set EMBED_PROVIDER to one of these in .env "
            f"(note: not every LLM_PROVIDER value supports embeddings)."
        )

    embed = build_provider_adapter(
        provider_registry=EMBED_REGISTRY,
        provider_name=provider,
        provider_kind="embedding",
        api_key_setting_path=EMBED_API_KEY_REQUIREMENTS.get(provider),
        unknown_provider_error=LLMProviderError,
        application_settings=s,
    )

    # Cache repeated texts in-process so identical strings are never
    # re-embedded (index + query of the same chunk is a common pattern).
    if s.embed_cache_enabled:
        from .cached_embed import CachedEmbed

        return CachedEmbed(embed, max_entries=s.embed_cache_size)
    return embed


def available_embed_providers() -> tuple[str, ...]:
    """Return a tuple of all registered embedding provider names."""
    return tuple(EMBED_REGISTRY.keys())
```

### `src/project6_1/domains/infrastructure/embed/cached_embed.py`

- **Issues:** 23 (P2)
- **What's in this file:** NEW FILE — async-safe LRU embedding cache.

```python
"""Embedding cache layer: skip re-embedding text we have already seen.

The same text is embedded twice in common RAG flows — once when a chunk
is indexed and again when the identical string comes back as a query —
so an in-process LRU in front of the provider cuts both latency and
provider cost. The cache is keyed by the SHA-256 of the text, bounded
by ``EMBED_CACHE_SIZE`` entries, and safe under concurrent async use.
"""

from __future__ import annotations

import asyncio
import hashlib
from collections import OrderedDict

from ....core.logging.setup import get_logger
from ...interfaces.embed.base import BaseEmbed, EmbedRequest


class CachedEmbed(BaseEmbed):
    """LRU-decorated embedding provider with async-safe access."""

    PROVIDER = "cached"

    def __init__(self, inner: BaseEmbed, *, max_entries: int = 512) -> None:
        self._inner = inner
        self._max_entries = max(1, max_entries)
        self._cache: OrderedDict[str, list[float]] = OrderedDict()
        self._lock = asyncio.Lock()
        self._hits = 0
        self._misses = 0
        # BaseEmbed implementations aren't required to define PROVIDER.
        provider = getattr(inner, "PROVIDER", "unknown")
        self._log = get_logger().bind(component="embed_cache", provider=str(provider))

    @property
    def inner_provider(self) -> str:
        """Name of the wrapped provider (useful for logs and health checks)."""
        return str(getattr(self._inner, "PROVIDER", "unknown"))

    @staticmethod
    def _key(text: str) -> str:
        """Cache key: sha256 of the exact text (embedding is text-sensitive)."""
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    async def generate_embedding(self, request: EmbedRequest) -> list[float]:
        """Return the cached vector for this text, or embed it once."""
        key = self._key(request["text"])

        async with self._lock:
            cached = self._cache.get(key)
            if cached is not None:
                self._cache.move_to_end(key)
                self._hits += 1
                self._log.debug("embed_cache_hit", hits=self._hits, misses=self._misses)
                return cached

        embedding = await self._inner.generate_embedding(request)

        async with self._lock:
            self._cache[key] = embedding
            self._cache.move_to_end(key)
            self._misses += 1
            while len(self._cache) > self._max_entries:
                self._cache.popitem(last=False)  # evict least-recently-used

        return embedding

    def stats(self) -> dict[str, int]:
        """Return hit/miss counters — handy for tests and dashboards."""
        return {
            "hits": self._hits,
            "misses": self._misses,
            "entries": len(self._cache),
            "max_entries": self._max_entries,
        }
```

## 5. Vector store


### `src/project6_1/domains/infrastructure/vector_store/factory.py`

- **Issues:** 4 (P0)
- **What's in this file:** Raises VectorStoreProviderError (was LLMProviderError).

```python
"""Factory for creating vector store provider instances."""

from __future__ import annotations

from ....core.config.settings import AppSettings, get_settings
from ....core.exceptions.vector_store import VectorStoreProviderError
from ...interfaces.vector_store.base import BaseVectorStore
from .builder import build_provider_adapter
from .qdrant_store import QdrantVectorStore

VECTOR_STORE_REGISTRY: dict[str, type[BaseVectorStore]] = {
    "qdrant": QdrantVectorStore,
}

API_KEY_REQUIREMENTS: dict[str, str] = {
    "qdrant": "qdrant_api_key",
}


def build_vector_store(settings: AppSettings | None = None) -> BaseVectorStore:
    """Create and return the configured vector store provider instance."""
    s = settings or get_settings()
    provider = s.vector_store_provider.lower()

    return build_provider_adapter(
        provider_registry=VECTOR_STORE_REGISTRY,
        provider_name=provider,
        provider_kind="vector store",
        api_key_setting_path=API_KEY_REQUIREMENTS.get(provider),
        application_settings=s,
        unknown_provider_error=VectorStoreProviderError,
    )


def available_vector_store_providers() -> tuple[str, ...]:
    """Return a tuple of all registered vector store provider names."""
    return tuple(VECTOR_STORE_REGISTRY.keys())
```

### `src/project6_1/domains/infrastructure/vector_store/qdrant_store.py`

- **Issues:** 12 (P1), 28 (P2)
- **What's in this file:** Startup dimension validation (_validate_collection_dimension) and payload indexes for allowlisted filter fields (_create_payload_indexes).

```python
"""Qdrant-backed vector store.

Supports dense similarity search and hybrid search (dense + sparse) via the
Query API. Requires qdrant-client >= 1.10 and a Qdrant server >= 1.10.
"""

from __future__ import annotations

from typing import Any, cast

from qdrant_client import QdrantClient, models

from ....core.config.settings import AppSettings
from ....core.exceptions.vector_store import EmbeddingDimensionMismatchError
from ....core.logging.setup import get_logger
from ...interfaces.vector_store.base import (
    BaseVectorStore,
    SearchQuery,
    SearchResult,
    VectorDocument,
)
from .filter_builder import QdrantFilterBuilder


class QdrantVectorStore(BaseVectorStore):
    """Vector store backed by Qdrant. Owns collection setup, upserts and search."""

    PROVIDER = "qdrant"

    # Named sparse vector used for the sparse half of hybrid search.
    SPARSE_VECTOR_NAME = "text_sparse"

    def __init__(self, settings: AppSettings) -> None:
        self._settings = settings
        self._log = get_logger().bind(provider=self.PROVIDER)
        self._filter_builder = QdrantFilterBuilder(settings)

        api_key: str | None = (
            settings.qdrant_api_key.get_secret_value() if settings.qdrant_api_key else None
        )

        # qdrant-client's own default timeout is only 5 seconds, which is
        # far too small for large upserts to a remote/cloud cluster — the
        # request dies with "ResponseHandlingException: The read operation
        # timed out". Use the configured (much larger) timeout instead.
        self._client = QdrantClient(
            url=settings.qdrant_url,
            api_key=api_key,
            timeout=settings.qdrant_timeout,
        )
        self._collection_name = settings.qdrant_collection_name
        self._vector_size = settings.qdrant_vector_size

        self._ensure_collection()
        self._validate_collection_dimension()

    def _validate_collection_dimension(self) -> None:
        """Compare the live collection's vector size with the configured one.

        A mismatch between the embedding provider's output and the Qdrant
        collection otherwise only surfaces at insert time (mid-pipeline);
        validating at startup turns it into an immediate, actionable
        configuration error instead.
        """
        try:
            info = self._client.get_collection(self._collection_name)
            vectors = info.config.params.vectors
            # Unnamed dense vector -> VectorParams; named vectors -> dict.
            if isinstance(vectors, models.VectorParams):
                live_size = int(vectors.size)
            else:  # pragma: no cover - only when named vectors are configured
                self._log.warning(
                    "collection_dimension_check_skipped",
                    collection=self._collection_name,
                    reason="named vector configuration",
                )
                return
        except Exception as error:
            # Introspection is best-effort: don't block startup on it.
            self._log.warning(
                "collection_dimension_check_failed",
                collection=self._collection_name,
                error=f"{type(error).__name__}: {error}",
            )
            return

        if live_size != self._vector_size:
            raise EmbeddingDimensionMismatchError(
                f"collection {self._collection_name!r} is configured for {live_size}-dimension "
                f"vectors but QDRANT_DIMENSION is {self._vector_size}. Fix: align "
                f"QDRANT_DIMENSION with the embedding provider's output size, or recreate "
                f"the collection at the new size."
            )

    def _ensure_collection(self) -> None:
        """Create the collection (one unnamed dense vector + one sparse vector) if missing."""
        if self._client.collection_exists(self._collection_name):
            return

        self._log.info(
            "creating_qdrant_collection",
            collection=self._collection_name,
            vector_size=self._vector_size,
        )
        self._client.create_collection(
            collection_name=self._collection_name,
            vectors_config=models.VectorParams(
                size=self._vector_size,
                distance=models.Distance.COSINE,
            ),
            sparse_vectors_config={
                self.SPARSE_VECTOR_NAME: models.SparseVectorParams(
                    index=models.SparseIndexParams(on_disk=False),
                ),
            },
        )
        self._create_payload_indexes()

    # Payload fields that are numeric, so they get an integer index (all
    # other allowlisted filter fields are keyword-indexed).
    _INTEGER_PAYLOAD_FIELDS = frozenset({"page", "chunk_index"})

    def _create_payload_indexes(self) -> None:
        """Index the allowlisted metadata filter fields at creation time.

        Indexed payload fields turn filtered searches from a full scan
        into an index lookup, so query-time filters stay fast. Indexing
        at collection setup (instead of at query time) also validates the
        allowlist once, when the collection is provisioned.
        """
        for field in sorted(self._settings.allowed_metadata_filter_fields):
            schema = (
                models.PayloadSchemaType.INTEGER
                if field in self._INTEGER_PAYLOAD_FIELDS
                else models.PayloadSchemaType.KEYWORD
            )
            try:
                self._client.create_payload_index(
                    collection_name=self._collection_name,
                    field_name=field,
                    field_schema=schema,
                )
            except Exception as error:
                # Indexing is an optimization: an old Qdrant server or a
                # pre-existing index must not block collection setup.
                self._log.warning(
                    "payload_index_skipped",
                    field=field,
                    error=f"{type(error).__name__}: {error}",
                )

    async def upsert(self, documents: list[VectorDocument]) -> None:
        """Insert or overwrite documents.

        Optional hybrid search: pass metadata["sparse_embedding"] as
        {"indices": [...], "values": [...]}. It's stored as a named sparse
        vector, not in the payload.
        """
        points: list[models.PointStruct] = []
        for doc in documents:
            # Fail fast with a clear message instead of letting Qdrant reply
            # "400 Vector dimension error: expected dim: 1024, got 3072".
            if len(doc["embedding"]) != self._vector_size:
                raise EmbeddingDimensionMismatchError(
                    f"embedding for document {doc['id']} has {len(doc['embedding'])} "
                    f"dimensions but collection {self._collection_name!r} expects "
                    f"{self._vector_size}. Fix: embed with output dimension "
                    f"{self._vector_size} (EMBED provider settings) or recreate the "
                    f"collection at the new size."
                )
            metadata = doc["metadata"]

            # "" is the key Qdrant uses for the unnamed (default) dense vector.
            vector: dict[str, Any] = {"": doc["embedding"]}
            payload: dict[str, Any] = {
                "text": doc["text"],
                **{k: v for k, v in metadata.items() if k != "sparse_embedding"},
            }

            sparse = cast("dict[str, Any] | None", metadata.get("sparse_embedding"))
            if sparse is not None:
                vector[self.SPARSE_VECTOR_NAME] = models.SparseVector(
                    indices=sparse["indices"],
                    values=sparse["values"],
                )

            points.append(models.PointStruct(id=doc["id"], vector=vector, payload=payload))

        self._client.upsert(collection_name=self._collection_name, points=points)
        self._log.info(
            "upserted_documents",
            count=len(documents),
            collection=self._collection_name,
        )

    async def search(self, query: SearchQuery) -> list[SearchResult]:
        """Return the best matches for a query embedding.

        Pass query["sparse_query_embedding"] as {"indices": [...], "values": [...]}
        to run hybrid search. Fused scores are RRF ranks, not cosine similarity.
        """
        search_filter = self._build_filter(query.get("filter"))
        sparse_query = cast("dict[str, Any] | None", query.get("sparse_query_embedding"))

        if sparse_query is not None:
            # Hybrid: fetch candidates from both vectors, then fuse ranks.
            # Filters must be applied inside each prefetch leg.
            response = self._client.query_points(
                collection_name=self._collection_name,
                prefetch=[
                    # Omitting "using" targets the unnamed dense vector.
                    models.Prefetch(
                        query=query["query_embedding"],
                        limit=query["top_k"],
                        filter=search_filter,
                    ),
                    models.Prefetch(
                        query=models.SparseVector(
                            indices=sparse_query["indices"],
                            values=sparse_query["values"],
                        ),
                        using=self.SPARSE_VECTOR_NAME,
                        limit=query["top_k"],
                        filter=search_filter,
                    ),
                ],
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                limit=query["top_k"],
                with_payload=True,
            )
        else:
            response = self._client.query_points(
                collection_name=self._collection_name,
                query=query["query_embedding"],
                limit=query["top_k"],
                query_filter=search_filter,
                with_payload=True,
            )

        search_results: list[SearchResult] = []
        for point in response.points:
            payload = point.payload or {}
            search_results.append(
                SearchResult(
                    id=str(point.id),
                    score=float(point.score),
                    text=str(payload.get("text") or ""),
                    metadata={k: v for k, v in payload.items() if k != "text"},
                )
            )

        self._log.info(
            "vector_search",
            results_count=len(search_results),
            collection=self._collection_name,
        )
        return search_results

    def _build_filter(self, raw: dict[str, Any] | None) -> models.Filter | None:
        """Convert caller filter conditions into a Qdrant filter.

        Accepts the shorthand form (``{"source": "report.pdf"}``) and the
        operator form (``{"page": {"op": "gte", "value": 3}}``). Fields not
        on the settings allowlist are rejected with an error.
        """
        return self._filter_builder.build(raw)

    async def delete(self, ids: list[str]) -> None:
        """Remove documents by ID."""
        self._client.delete(
            collection_name=self._collection_name,
            points_selector=models.PointIdsList(
                points=cast("list[models.ExtendedPointId]", ids),
            ),
        )
        self._log.info(
            "deleted_documents",
            count=len(ids),
            collection=self._collection_name,
        )
```

## 6. Semantic cache


### `src/project6_1/domains/infrastructure/cache/redis_cache.py`

- **Issues:** 6 (P0)
- **What's in this file:** Lookup: RediSearch KNN fast path + bounded SCAN fallback (CACHE_MAX_SCAN_KEYS). Entries are HASHes (payload + float32 emb blob + scope TAG); legacy string entries still readable.

```python
"""Redis-backed semantic cache.

Stores query/answer pairs in Redis (self-hosted or Redis Cloud — point
REDIS_URL at your Cloud endpoint, e.g.
``rediss://default:<password>@<host>:<port>``).

Lookup strategy (fast path first):

* **RediSearch vector search** — when the RediSearch module is available
  (Redis Stack, Redis Cloud with search) each entry is a small HASH with
  a float32 ``emb`` blob and lookups run a KNN query against a per-
  namespace index. This is O(log n), never scans.
* **Bounded SCAN fallback** — on Redis plans without the search module
  the lookup scans at most ``CACHE_MAX_SCAN_KEYS`` keys per scope and
  scores them in-process with numpy cosine similarity. The bound keeps
  latency predictable and prevents memory exhaustion on huge scopes;
  the scope cap (``CACHE_MAX_ENTRIES_PER_SCOPE``) keeps the miss rate
  low in practice.

Storage format: one Redis key per entry, ``{namespace}:{scope}:{uuid}``,
type HASH with fields ``payload`` (JSON: query, answer) and ``emb``
(float32 blob), expiry = CACHE_TTL_SECONDS. Legacy entries written by
older versions (plain JSON strings) are still readable.

Redis is treated as an optimization, never a dependency: any Redis
error is logged and turned into a miss so the request still succeeds.
"""

from __future__ import annotations

import json
import re
import uuid
from typing import Any, cast

import numpy as np
import redis.asyncio as aioredis

from ....core.config.settings import AppSettings
from ....core.logging.setup import get_logger
from ...interfaces.semantic_cache.base import BaseSemanticCache, CacheHit


class RedisSemanticCache(BaseSemanticCache):
    """Semantic cache backed by Redis, scoped and TTL-limited."""

    PROVIDER = "redis"

    def __init__(self, settings: AppSettings, client: aioredis.Redis | None = None) -> None:
        self._settings = settings
        self._log = get_logger().bind(component="semantic_cache", provider=self.PROVIDER)
        # An injected client (tests, custom pools) wins over building one.
        self._client = client or aioredis.from_url(
            settings.redis_url,
            decode_responses=False,
            socket_timeout=5.0,
            socket_connect_timeout=5.0,
        )
        # KNN availability is probed once and cached for the process.
        self._search_checked = False
        self._search_ok = False
        self._index_dim = 0

    # ---- keys and indexing ---------------------------------------------------

    def _key(self, scope: str) -> str:
        """Prefix that every entry of one scope shares."""
        return f"{self._settings.cache_namespace}:{scope}"

    def _scope_pattern(self, scope: str) -> str:
        """Return the SCAN pattern that covers every key in one scope."""
        return f"{self._key(scope)}:*"

    def _index_name(self) -> str:
        """One RediSearch index per namespace covers every scope in it."""
        return f"{self._settings.cache_namespace}:idx"

    async def _ensure_search_index(self, dim: int) -> bool:
        """Create the KNN index if the RediSearch module is available.

        Returns True when lookups can use vector search. The check runs
        once per process; a module-free Redis (many managed plans) simply
        keeps the bounded-scan fallback.
        """
        if not self._settings.cache_use_redis_search:
            return False
        if self._search_checked:
            return self._search_ok and self._index_dim == dim

        self._search_checked = True
        try:
            from redis.commands.search.field import VectorField
            from redis.commands.search.index_definition import IndexDefinition, IndexType

            await self._client.ft(self._index_name()).create_index(
                fields=[
                    VectorField(
                        "emb",
                        "HNSW",
                        {"TYPE": "FLOAT32", "DIM": dim, "DISTANCE_METRIC": "COSINE"},
                    ),
                ],
                definition=IndexDefinition(
                    prefix=[f"{self._key('')}:*"], index_type=IndexType.HASH
                ),
            )
            self._search_ok = True
            self._index_dim = dim
            self._log.info("cache_vector_index_created", index=self._index_name(), dim=dim)
        except Exception as exc:
            # No RediSearch module (or an older index shape) — scan fallback.
            self._search_ok = False
            self._log.info(
                "cache_vector_search_unavailable",
                error=f"{type(exc).__name__}: {exc}",
            )
        return self._search_ok

    # ---- storage helpers -----------------------------------------------------

    async def _scan_keys(self, scope: str, *, limit: int | None = None) -> list[bytes]:
        """Collect cache keys in one scope as plain bytes.

        ``limit`` bounds the scan (default: ``cache_max_scan_keys``) so a
        lookup can never walk an unbounded keyspace; pass ``limit=None``
        for admin operations (clear, cap enforcement) that must see all.
        """
        max_keys = self._settings.cache_max_scan_keys if limit is None else limit
        # redis-py ships partial type stubs: cast the iterator once so the
        # rest of the file works with concrete `bytes` keys.
        iterator = cast(
            "Any",
            self._client.scan_iter(match=self._scope_pattern(scope), count=min(max_keys, 100)),
        )
        keys: list[bytes] = []
        truncated = False
        async for key in iterator:
            if len(keys) >= max_keys:
                truncated = True
                break
            keys.append(key)
        if truncated:
            self._log.warning(
                "cache_scan_truncated",
                scope=scope,
                examined=len(keys),
                limit=max_keys,
            )
        return keys

    async def _load_entries(self, keys: list[bytes]) -> list[dict[str, Any] | None]:
        """Read one entry per key. Handles HASH (current) and STRING (legacy)."""
        if not keys:
            return []

        types: list[bytes] = []
        for key in keys:
            types.append(cast("bytes", await self._client.type(key)))

        entries: list[dict[str, Any] | None] = []
        for key, kind in zip(keys, types, strict=True):
            if kind == b"hash":
                entries.append(self._decode_hash(await self._client.hgetall(key)))
            elif kind == b"string":
                raw = await self._client.get(key)
                entries.append(self._decode_legacy_string(raw, key=key))
            else:
                entries.append(None)
        return entries

    async def lookup(self, embedding: list[float], *, scope: str = "default") -> CacheHit | None:
        """Return the best cached answer above the similarity threshold, else None."""
        try:
            return await self._lookup_inner(embedding, scope=scope)
        except Exception as exc:
            self._log.warning("cache_lookup_failed", error=f"{type(exc).__name__}: {exc}")
            return None

    async def _lookup_inner(self, embedding: list[float], *, scope: str) -> CacheHit | None:
        """Score the scope's entries and keep the best match above threshold."""
        query_vector = np.asarray(embedding, dtype=np.float32)
        query_norm = float(np.linalg.norm(query_vector))
        if query_norm == 0:  # a zero vector can't be scored
            return None

        hit = await self._knn_lookup(query_vector, query_norm, scope=scope)
        if hit is not None:
            return hit
        return await self._scan_lookup(embedding, query_norm, scope=scope)

    # ---- fast path: RediSearch KNN -------------------------------------------

    async def _knn_lookup(
        self,
        query_vector: np.ndarray,
        query_norm: float,
        *,
        scope: str,
    ) -> CacheHit | None:
        """KNN lookup via RediSearch. None when unavailable or no match."""
        if not self._search_checked:
            # Entries from a previous process may exist with an index
            # already; probing here would need the stored dim, so only
            # report availability once a store created the index.
            return None
        if not self._search_ok:
            return None

        blob = query_vector.astype(np.float32).tobytes()
        # TAG-filter to one scope so lookups never cross tenant boundaries.
        # TAG query syntax escapes everything except word characters.
        escaped = re.sub(r"(\W)", r"\\\1", scope)
        try:
            from redis.commands.search.query import Query

            knn = Query(f"@scope:{{{escaped}}} =>[KNN 1 @emb $vec AS vector_score]").dialect(2)
            result = await self._client.ft(self._index_name()).search(
                knn,
                query_params={"vec": blob},
            )
        except Exception as exc:
            # Dim mismatch, index dropped, module flaked — fall back safely.
            self._log.warning(
                "cache_knn_failed",
                error=f"{type(exc).__name__}: {exc}",
            )
            return None

        if not result.total or not result.docs:
            return None

        doc = result.docs[0]
        raw = cast("Any", await self._client.hgetall(doc.id))
        entry = self._decode_hash(raw)
        if entry is None or len(entry["embedding"]) != len(query_vector):
            return None

        stored_vector = np.asarray(entry["embedding"], dtype=np.float32)
        stored_norm = float(np.linalg.norm(stored_vector))
        if stored_norm == 0 or query_norm == 0:
            return None

        similarity = float(np.dot(query_vector, stored_vector) / (query_norm * stored_norm))
        if similarity < self._settings.cache_similarity_threshold:
            return None

        self._log.info("cache_hit", scope=scope, similarity=round(similarity, 4), mode="knn")
        return CacheHit(answer=entry["answer"], similarity=similarity, cache_key=doc.id)

    # ---- fallback path: bounded scan -----------------------------------------

    async def _scan_lookup(
        self,
        embedding: list[float],
        query_norm: float,
        *,
        scope: str,
    ) -> CacheHit | None:
        """Bounded SCAN + in-process cosine scoring (module-free Redis)."""
        keys = await self._scan_keys(scope)
        if not keys:
            return None

        entries = await self._load_entries(keys)
        query_vector = np.asarray(embedding, dtype=np.float32)

        best_similarity = -1.0
        best: CacheHit | None = None
        for key, entry in zip(keys, entries, strict=True):
            if entry is None or len(entry["embedding"]) != len(embedding):
                continue

            stored_vector = np.asarray(entry["embedding"], dtype=np.float32)
            stored_norm = float(np.linalg.norm(stored_vector))
            if stored_norm == 0:
                continue

            similarity = float(np.dot(query_vector, stored_vector) / (query_norm * stored_norm))
            if similarity > best_similarity:
                best_similarity = similarity
                best = CacheHit(
                    answer=entry["answer"],
                    similarity=similarity,
                    cache_key=key.decode("utf-8", errors="replace"),
                )

        if best is None or best_similarity < self._settings.cache_similarity_threshold:
            return None

        self._log.info(
            "cache_hit",
            scope=scope,
            similarity=round(best_similarity, 4),
            mode="scan",
        )
        return best

    async def store(
        self,
        *,
        query: str,
        answer: str,
        embedding: list[float],
        scope: str = "default",
    ) -> None:
        """Cache one query/answer pair with the configured TTL."""
        payload = json.dumps(
            {"query": query, "answer": answer},
            separators=(",", ":"),
        )
        key = f"{self._key(scope)}:{uuid.uuid4().hex}"
        emb_blob = np.asarray(embedding, dtype=np.float32).tobytes()

        try:
            async with self._client.pipeline(transaction=True) as pipe:
                pipe.hset(
                    key,
                    mapping={"payload": payload, "emb": emb_blob, "scope": scope},
                )
                pipe.expire(key, self._settings.cache_ttl_seconds)
                await pipe.execute()
            await self._ensure_search_index(len(embedding))
            await self._enforce_scope_cap(scope)
        except Exception as exc:
            self._log.warning("cache_store_failed", error=f"{type(exc).__name__}: {exc}")

    async def _enforce_scope_cap(self, scope: str) -> None:
        """Evict closest-to-expiry entries when a scope exceeds its cap."""
        keys = await self._scan_keys(scope, limit=None)
        excess = len(keys) - self._settings.cache_max_entries_per_scope
        if excess <= 0:
            return

        # Lowest TTL expires first anyway — evict those, they'd vanish soonest.
        ttl_map: list[tuple[bytes, int]] = []
        for key in keys:
            ttl = await self._client.ttl(key)
            ttl_map.append((key, int(ttl)))
        ttl_map.sort(key=lambda item: item[1])

        evict = [key for key, _ in ttl_map[:excess]]
        if evict:
            await self._client.delete(*evict)
            self._log.info("cache_evicted", scope=scope, count=len(evict))

    async def clear(self, scope: str = "default") -> int:
        """Delete every entry in a scope. Returns the number removed."""
        try:
            keys = await self._scan_keys(scope, limit=None)
            if not keys:
                return 0
            removed = int(await self._client.delete(*keys))
            self._log.info("cache_cleared", scope=scope, count=removed)
            return removed
        except Exception as exc:
            self._log.warning("cache_clear_failed", error=f"{type(exc).__name__}: {exc}")
            return 0

    async def ping(self) -> bool:
        """Return True if Redis answers PING."""
        try:
            pong = await self._client.ping()  # pyright: ignore[reportUnknownMemberType]
            return bool(cast("object", pong))
        except Exception as exc:
            self._log.warning("cache_ping_failed", error=f"{type(exc).__name__}: {exc}")
            return False

    # ---- decoding ------------------------------------------------------------

    async def _load_entries(self, keys: list[bytes]) -> list[dict[str, Any] | None]:
        """Read one entry per key. Handles HASH (current) and STRING (legacy)."""
        if not keys:
            return []

        types: list[bytes] = []
        for key in keys:
            types.append(cast("bytes", await self._client.type(key)))

        entries: list[dict[str, Any] | None] = []
        for key, kind in zip(keys, types, strict=True):
            if kind == b"hash":
                entries.append(self._decode_hash(await self._client.hgetall(key)))
            elif kind == b"string":
                raw = await self._client.get(key)
                entries.append(self._decode_legacy_string(raw, key=key))
            else:
                entries.append(None)
        return entries

    def _decode_hash(self, raw: dict[bytes, bytes]) -> dict[str, Any] | None:
        """Parse one HASH entry (payload JSON + float32 embedding blob)."""
        if not raw:
            return None
        try:
            payload = json.loads(raw[b"payload"])
            emb_blob = raw[b"emb"]
        except (KeyError, json.JSONDecodeError, UnicodeDecodeError):
            return self._corrupt(None)
        if not isinstance(payload, dict):
            return self._corrupt(None)

        answer = payload.get("answer")
        if not isinstance(answer, str) or not emb_blob:
            return self._corrupt(None)

        embedding = np.frombuffer(emb_blob, dtype=np.float32).tolist()
        return {"answer": answer, "embedding": embedding}

    def _decode_legacy_string(self, raw: bytes | None, *, key: bytes) -> dict[str, Any] | None:
        """Parse one legacy STRING entry (single JSON blob with embedding)."""
        if raw is None:
            return None
        try:
            entry = json.loads(raw)
        except (json.JSONDecodeError, UnicodeDecodeError):
            return self._corrupt(key)

        if not isinstance(entry, dict):
            return self._corrupt(key)

        typed = cast("dict[str, Any]", entry)
        answer = typed.get("answer")
        embedding = typed.get("embedding")
        if isinstance(answer, str) and isinstance(embedding, list):
            return {"answer": answer, "embedding": embedding}
        return self._corrupt(key)

    def _corrupt(self, key: bytes | None) -> None:
        """Log a corrupt cache entry (when we know its key) and skip it."""
        if key is not None:
            self._log.warning("cache_entry_corrupt", key=key.decode("utf-8", errors="replace"))
        return None
```

## 7. Ingestion


### `src/project6_1/domains/infrastructure/ingestion/service.py`

- **Issues:** 7 (P0), 8 (P0), 16 (P1)
- **What's in this file:** Batch-transactional ingest_and_index with best-effort rollback; point IDs via point_id_from; batch size from settings.

```python
"""Ingestion orchestrator: upload -> load -> split (-> embed -> index).

``ingest`` is the deterministic local pipeline: it stages files, parses
them into documents and splits those into chunks. ``ingest_and_index``
extends it with the remote half — chunk embeddings via the configured
embed provider and an upsert into the configured vector store — so a
single call takes a file from raw upload to searchable.
"""

from __future__ import annotations

from pathlib import Path

from ....core.config.settings import AppSettings, get_settings
from ....core.exceptions.ingestion import IndexingError
from ....core.logging.setup import get_logger
from ...interfaces.embed.base import BaseEmbed
from ...interfaces.ingestion.base import (
    BaseLoader,
    BaseSplitter,
    Chunk,
    Document,
    IngestionResult,
    SourceFile,
)
from ...interfaces.vector_store.base import BaseVectorStore, VectorDocument
from .factory import build_loader, build_splitter
from .shared import point_id_from
from .upload import stage_upload


class IngestionService:
    """Facade over the ingestion pipeline; embed/index parts are optional."""

    def __init__(
        self,
        settings: AppSettings | None = None,
        *,
        embed: BaseEmbed | None = None,
        vector_store: BaseVectorStore | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._embed = embed
        self._vector_store = vector_store
        self._log = get_logger().bind(service="ingestion")

    # ---- pipeline stages -----------------------------------------------------

    def upload(
        self,
        source: str | Path | bytes,
        *,
        filename: str | None = None,
    ) -> list[SourceFile]:
        """Stage files for ingestion; see :func:`stage_upload` for inputs."""
        return stage_upload(source, filename=filename, settings=self._settings)

    def load(self, files: list[SourceFile]) -> list[Document]:
        """Parse staged files into documents using the type-matched loader."""
        documents: list[Document] = []
        for file in files:
            loader = self._loader_for(file)
            documents.extend(loader.load(file))
        self._log.info("load_stage_done", files=len(files), documents=len(documents))
        return documents

    def split(self, documents: list[Document]) -> list[Chunk]:
        """Turn documents into retrieval-ready chunks."""
        chunks = self._splitter().split(documents)
        self._log.info("split_stage_done", documents=len(documents), chunks=len(chunks))
        return chunks

    def ingest(
        self,
        source: str | Path | bytes,
        *,
        filename: str | None = None,
    ) -> IngestionResult:
        """Run upload -> load -> split and return everything produced."""
        files = self.upload(source, filename=filename)
        documents = self.load(files)
        chunks = self.split(documents)
        self._log.info(
            "ingestion_complete",
            files=len(files),
            documents=len(documents),
            chunks=len(chunks),
        )
        return IngestionResult(files=files, documents=documents, chunks=chunks, warnings=[])

    # ---- indexing ------------------------------------------------------------

    async def ingest_and_index(
        self,
        source: str | Path | bytes,
        *,
        filename: str | None = None,
    ) -> IngestionResult:
        """Run the full pipeline and index the chunks into the vector store.

        Chunk IDs are converted to dashed UUIDs (Qdrant point IDs must be
        UUIDs or integers); metadata stays in the payload unchanged.

        Indexing is batch-transactional: if any batch fails, the batches
        already upserted are deleted (best effort) so the vector store is
        never left with a partial document.
        """
        result = self.ingest(source, filename=filename)
        if not result["chunks"]:
            self._log.warning("index_skipped", reason="no chunks produced")
            return result

        vector_store = self._vector_store or self._build_vector_store()
        embed = self._embed or self._build_embed()

        batch_size = self._settings.ingest_batch_size
        total = len(result["chunks"])
        upserted_ids: list[str] = []
        try:
            for start in range(0, total, batch_size):
                batch = result["chunks"][start : start + batch_size]
                vector_documents = [await self._embed_chunk(embed, chunk) for chunk in batch]
                await vector_store.upsert(vector_documents)
                upserted_ids.extend(doc["id"] for doc in vector_documents)
                self._log.info(
                    "index_batch_upserted",
                    upserted=len(batch),
                    total=total,
                )
        except Exception as exc:
            await self._rollback_index(vector_store, upserted_ids, cause=exc)
            raise IndexingError(
                f"indexing failed after upserting {len(upserted_ids)} chunks; "
                f"the affected points were rolled back: {exc}"
            ) from exc

        return result

    async def _rollback_index(
        self,
        vector_store: BaseVectorStore,
        upserted_ids: list[str],
        *,
        cause: Exception,
    ) -> None:
        """Best-effort removal of already-upserted points after a failure."""
        if not upserted_ids:
            return
        try:
            await vector_store.delete(upserted_ids)
            self._log.warning(
                "index_rolled_back",
                removed=len(upserted_ids),
                error=f"{type(cause).__name__}: {cause}",
            )
        except Exception as rollback_error:
            # Don't mask the original failure; surface the rollback one too.
            self._log.error(
                "index_rollback_failed",
                attempted=len(upserted_ids),
                error=f"{type(rollback_error).__name__}: {rollback_error}",
            )

    async def _embed_chunk(self, embed: BaseEmbed, chunk: Chunk) -> VectorDocument:
        """Embed one chunk and shape it as a vector-store document."""
        embedding = await embed.generate_embedding({"text": chunk["text"]})
        return VectorDocument(
            id=point_id_from(chunk["id"]),
            text=chunk["text"],
            embedding=embedding,
            metadata=chunk["metadata"],
        )

    def _build_embed(self) -> BaseEmbed:
        # Imported lazily: provider adapters pull heavy SDKs; the pure
        # load/split pipeline must not require any API keys.
        from ..embed.factory import build_embed

        return build_embed(self._settings)

    def _build_vector_store(self) -> BaseVectorStore:
        from ..vector_store.factory import build_vector_store

        return build_vector_store(self._settings)

    # ---- adapters ------------------------------------------------------------

    def _loader_for(self, file: SourceFile) -> BaseLoader:
        """Build the loader registered for this file's type."""
        return build_loader(file["file_type"], self._settings)

    def _splitter(self) -> BaseSplitter:
        """Build the configured chunk splitter."""
        return build_splitter(self._settings)
```

### `src/project6_1/domains/infrastructure/ingestion/shared.py`

- **Issues:** 8 (P0)
- **What's in this file:** point_id_from(): dashed UUIDs, bare 32-hex, or deterministic UUIDv5.

```python
"""Small helpers shared across ingestion adapters."""

from __future__ import annotations

import hashlib
import re
import unicodedata
import uuid
from pathlib import Path
from typing import Any

_SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")
_SLUG = re.compile(r"-{2,}")


def document_id(source: str, content: Any, *extra: Any) -> str:
    """Deterministic document/chunk ID: stable across re-ingestion of the same file.

    A pure hash (not a random UUID) means re-uploading an unchanged file
    produces the same IDs, so vector-store upserts overwrite cleanly
    instead of duplicating.
    """
    digest = hashlib.sha1(  # noqa: S324 - identity, not security
        "|".join(str(part) for part in (source, *extra, content)).encode("utf-8")
    ).hexdigest()
    return digest[:32]


def point_id_from(raw: str) -> str:
    """Convert a chunk/document ID into a dashed UUID (vector-store point ID).

    Vector stores such as Qdrant require point IDs to be UUIDs or integers.
    Accepts what the pipeline actually produces:

    * 32-hex strings from :func:`document_id` (no dashes) — packed as-is;
    * UUIDs that already contain dashes (``uuid.UUID(hex=...)`` crashes on
      those, so parsing is tried in tolerant forms first);
    * anything else (custom caller IDs) — folded into a deterministic
      UUIDv5, so the same input always maps to the same point ID and
      re-ingestion stays overwrite-safe.
    """
    text = raw.strip()
    try:
        return str(uuid.UUID(text))  # dashed / braced / urn forms
    except ValueError:
        pass
    try:
        return str(uuid.UUID(hex=text.replace("-", "").lower()))  # bare 32-hex
    except ValueError:
        return str(uuid.uuid5(uuid.NAMESPACE_URL, text))


def suffix_of(filename: str) -> str:
    """Return the lowercased extension of ``filename`` without the dot.

    Compound extensions used by real-world documents (``.tar.gz`` is not
    one of them, but ``report.PDF`` is) are normalized to lowercase.
    Files with no extension map to an empty string.
    """
    suffix = Path(filename).suffix.lower()
    return suffix[1:] if suffix.startswith(".") else suffix


def rows_to_markdown(rows: list[list[str]]) -> str:
    """Render table rows as a GitHub-flavored markdown table.

    The first row is treated as the header. Empty tables return "".
    Cell values have newlines flattened so each row is one line.
    """
    cleaned = [[str(cell).replace("\n", " ").strip() for cell in row] for row in rows if row]
    if not cleaned:
        return ""
    width = max(len(row) for row in cleaned)
    cleaned = [row + [""] * (width - len(row)) for row in cleaned]

    def _line(cells: list[str]) -> str:
        return "| " + " | ".join(cells) + " |"

    header = _line(cleaned[0])
    divider = "| " + " | ".join(["---"] * width) + " |"
    body = [_line(row) for row in cleaned[1:]]
    return "\n".join([header, divider, *body])


def sanitize_filename(filename: str, target_dir: Path) -> str:
    """Return a safe, unique filename inside ``target_dir``.

    Strips directory components, unicode-normalizes, replaces unsafe
    characters, and adds a short numeric suffix if the name already
    exists (``report.pdf`` -> ``report-1.pdf``) so staged uploads never
    overwrite each other.
    """
    stem = Path(filename.replace("\\", "/")).name
    stem = unicodedata.normalize("NFKC", stem).strip()
    cleaned = _SLUG.sub("-", _SAFE_NAME.sub("-", stem)) or "upload"

    # Keep the extension; collapse runs of dashes in the stem only.
    path = Path(cleaned)
    ext = path.suffix.lower()
    stem_part = path.stem.strip("-") or "upload"

    candidate = f"{stem_part}{ext}"
    counter = 1
    while (target_dir / candidate).exists():
        candidate = f"{stem_part}-{counter}{ext}"
        counter += 1
    return candidate
```

### `src/project6_1/domains/infrastructure/ingestion/upload.py`

- **Issues:** 9 (P0), 15 (P1)
- **What's in this file:** Magic-byte signature verification (_check_magic_bytes) + defense-in-depth staged-path containment check.

```python
"""Upload staging: validate and stage files into the ingest upload directory.

Staging is the first ingestion stage. Whatever the caller hands over — a
local path, a directory, raw bytes, or a URL — it ends up as a
:class:`~project6_1.domains.interfaces.ingestion.SourceFile` inside the
configured upload directory, ready for a loader. Only extensions with a
registered loader are accepted; see the factory's ``LOADER_REGISTRY``.

Two security controls apply to every staged file:

* filenames are sanitized (directory components stripped, unsafe
  characters replaced) so a hostile name like ``../../etc/cron.d/x`` can
  never write outside the upload directory;
* binary formats with a fixed file signature (PDF, OOXML zip) have their
  magic bytes verified, so an ``.exe`` renamed to ``.pdf`` is rejected
  instead of trusting the spoofable extension alone.
"""

from __future__ import annotations

import shutil
import uuid
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from ....core.config.settings import AppSettings, get_settings
from ....core.exceptions.ingestion import (
    FileTooLargeError,
    UnsupportedFileTypeError,
    UploadStagingError,
)
from ....core.logging.setup import get_logger
from ...interfaces.ingestion.base import SourceFile
from .factory import LOADER_REGISTRY
from .shared import sanitize_filename, suffix_of

_log = get_logger().bind(component="upload")

# First bytes that identify binary formats with a fixed signature. Formats
# with no meaningful signature (txt, md, csv, json, html) are validated by
# their loaders instead.
_MAGIC_SIGNATURES: dict[str, tuple[bytes, ...]] = {
    "pdf": (b"%PDF-",),
    "docx": (b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08"),  # OOXML = zip local header
}

_MAGIC_HEAD_BYTES = max(len(sig) for sigs in _MAGIC_SIGNATURES.values() for sig in sigs)


def _check_magic_bytes(file_type: str, head: bytes, name: str) -> None:
    """Reject files whose content doesn't match their claimed binary format.

    Extension checks are spoofable (``payload.exe`` renamed to
    ``report.pdf``); this verifies the actual file signature for formats
    that have one. Text-like formats have no fixed signature and pass.
    """
    signatures = _MAGIC_SIGNATURES.get(file_type)
    if signatures is None:
        return
    if not any(head.startswith(sig) for sig in signatures):
        raise UnsupportedFileTypeError(
            f"{name}: content does not match a {file_type} file "
            f"(file signature check failed); the extension may be spoofed"
        )


def stage_upload(
    source: str | Path | bytes,
    *,
    filename: str | None = None,
    settings: AppSettings | None = None,
) -> list[SourceFile]:
    """Validate and stage one or more files, returning what was staged.

    Accepted inputs:

    - ``str``/``Path`` pointing to a file or a directory (directories are
      walked recursively and every supported file inside is staged).
    - ``str`` starting with ``http://`` or ``https://`` — the file is
      downloaded into the upload directory.
    - ``bytes`` — raw file content; ``filename`` must name its extension
      (e.g. ``"report.pdf"``).

    Files are copied into ``settings.ingest_upload_dir`` (created on
    demand), so the caller's originals are never touched. Size, emptiness
    and extension are validated here — loaders can trust staged files.
    """
    s = settings or get_settings()
    upload_dir = Path(s.ingest_upload_dir).resolve()
    upload_dir.mkdir(parents=True, exist_ok=True)

    max_bytes = max(s.ingest_max_file_mb, 0) * 1024 * 1024

    if isinstance(source, bytes):
        return _stage_bytes(source, filename, upload_dir, max_bytes)
    return _stage_path(Path(source), filename, upload_dir, max_bytes)


def _stage_path(
    source: Path,
    filename: str | None,
    upload_dir: Path,
    max_bytes: int,
) -> list[SourceFile]:
    """Stage a file or every supported file inside a directory."""
    text = str(source)

    if text.startswith(("http://", "https://")):
        return [_stage_url(text, filename, upload_dir, max_bytes)]

    if not source.exists():
        raise UploadStagingError(f"Upload source does not exist: {source}")

    if source.is_dir():
        staged: list[SourceFile] = []
        for child in sorted(source.rglob("*")):
            if child.is_file() and suffix_of(child.name) in LOADER_REGISTRY:
                staged.extend(_stage_file(child, None, upload_dir, max_bytes))
        if not staged:
            raise UnsupportedFileTypeError(
                f"Directory {source} contains no files with a supported "
                f"extension; supported: {sorted(LOADER_REGISTRY)}"
            )
        return staged

    return _stage_file(source, filename, upload_dir, max_bytes)


def _stage_file(
    path: Path,
    filename: str | None,
    upload_dir: Path,
    max_bytes: int,
) -> list[SourceFile]:
    """Stage a single on-disk file."""
    original = filename or path.name
    file_type = suffix_of(original)

    if file_type not in LOADER_REGISTRY:
        raise UnsupportedFileTypeError(
            f"No loader handles file type {file_type!r} ({original}); "
            f"supported: {sorted(LOADER_REGISTRY)}"
        )
    if not path.is_file():
        raise UploadStagingError(f"Upload source is not a regular file: {path}")

    size = path.stat().st_size
    if size == 0:
        raise UploadStagingError(f"Upload source is empty: {path}")
    _check_size(size, original, max_bytes)
    with path.open("rb") as handle:
        _check_magic_bytes(file_type, handle.read(_MAGIC_HEAD_BYTES), original)

    target = upload_dir / sanitize_filename(original, upload_dir)
    if target.parent.resolve() != upload_dir.resolve():  # defense in depth
        raise UploadStagingError(f"Staged path escaped the upload directory: {target}")
    if path.resolve() != target.resolve():
        shutil.copy2(path, target)

    staged: SourceFile = {
        "path": str(target),
        "filename": target.name,
        "file_type": file_type,
        "size_bytes": size,
    }
    _log.info("file_staged", filename=target.name, size_bytes=size)
    return [staged]


def _stage_bytes(
    data: bytes,
    filename: str | None,
    upload_dir: Path,
    max_bytes: int,
) -> list[SourceFile]:
    """Stage raw bytes under the given (or a generated) filename."""
    if not data:
        raise UploadStagingError("Uploaded bytes are empty")

    original = filename or f"upload-{uuid.uuid4().hex[:8]}.bin"
    file_type = suffix_of(original)
    if file_type not in LOADER_REGISTRY:
        raise UnsupportedFileTypeError(
            f"No loader handles file type {file_type!r} ({original}); "
            f"supported: {sorted(LOADER_REGISTRY)}"
        )
    _check_size(len(data), original, max_bytes)
    _check_magic_bytes(file_type, data[:_MAGIC_HEAD_BYTES], original)

    target = upload_dir / sanitize_filename(original, upload_dir)
    if target.parent.resolve() != upload_dir.resolve():  # defense in depth
        raise UploadStagingError(f"Staged path escaped the upload directory: {target}")
    target.write_bytes(data)

    staged: SourceFile = {
        "path": str(target),
        "filename": target.name,
        "file_type": file_type,
        "size_bytes": len(data),
    }
    _log.info("file_staged", filename=target.name, size_bytes=len(data))
    return [staged]


def _stage_url(
    url: str,
    filename: str | None,
    upload_dir: Path,
    max_bytes: int,
) -> SourceFile:
    """Download a URL into the upload directory and stage it."""
    name = filename or Path(urlparse(url).path).name or "download.bin"
    file_type = suffix_of(name)
    if file_type not in LOADER_REGISTRY:
        raise UnsupportedFileTypeError(
            f"No loader handles file type {file_type!r} ({name}); "
            f"supported: {sorted(LOADER_REGISTRY)}"
        )

    request = Request(url, headers={"User-Agent": "project6-1-ingest/0.1"})  # noqa: S310
    try:
        with urlopen(request, timeout=30) as response:  # noqa: S310
            data = response.read(max_bytes + 1 if max_bytes else None)
    except OSError as error:
        raise UploadStagingError(f"Could not download {url}: {error}") from error

    return _stage_bytes(data, name, upload_dir, max_bytes)[0]


def _check_size(size: int, name: str, max_bytes: int) -> None:
    """Raise when ``size`` exceeds the configured limit."""
    if max_bytes and size > max_bytes:
        raise FileTooLargeError(
            f"{name} is {size} bytes; the limit is {max_bytes} bytes (INGEST_MAX_FILE_MB)"
        )
```

### `src/project6_1/domains/infrastructure/ingestion/pdf_loader.py`

- **Issues:** 10 (P0)
- **What's in this file:** _ocr_page(): OCRs image-only pages when INGEST_ENABLE_OCR=true; graceful skip when tesseract is missing.

```python
"""PDF loader: text and table extraction with pymupdf, optional OCR.

Strategy per page (document order is preserved):

1. **Tables** — ``page.find_tables()`` detects ruled and borderless
   tables; each becomes a markdown :class:`Document` (``kind="table"``).
2. **Text** — text blocks lying inside a table bbox are skipped (they
   are table cell text); the rest are joined in reading order
   (``kind="text"``).
3. **Image-only pages** — a page with no text layer and no tables (a
   scan) is rasterized and OCR'd when ``INGEST_ENABLE_OCR`` is true
   (``kind="ocr"``). Without OCR (or when the ``tesseract`` binary is
   missing) the page yields nothing and is logged.

OCR needs the ``tesseract`` executable on PATH (``pytesseract`` only
drives it); its language packs must cover ``INGEST_OCR_LANGUAGE``.
"""

from __future__ import annotations

import io
from typing import Any

import pymupdf

from ....core.config.settings import AppSettings, get_settings
from ....core.exceptions.ingestion import DocumentLoadError
from ....core.logging.setup import get_logger
from ...interfaces.ingestion.base import BaseLoader, Document, SourceFile
from .shared import document_id

# A text block overlapping a table bbox by this share of its area counts
# as table content (bboxes can undershoot the drawn grid slightly).
_TABLE_OVERLAP_SHARE = 0.5

# Table bboxes are grown by this many points per side before overlap tests.
_TABLE_BBOX_PAD = 6.0


class PdfLoader(BaseLoader):
    """Loads text and tables from PDFs; OCRs scanned pages when enabled."""

    supported_extensions = ("pdf",)

    def __init__(self, settings: AppSettings | None = None) -> None:
        self._settings = settings or get_settings()
        self._log = get_logger().bind(loader="pdf")

    def load(self, source: SourceFile) -> list[Document]:
        """Parse a staged PDF into page-ordered text/table documents."""
        documents: list[Document] = []

        # pymupdf ships only partial type stubs; objects are kept as Any
        # at this boundary so the strict checker sees our types.
        pdf_doc: Any = None
        try:
            pdf_doc = pymupdf.open(source["path"])
            for page_number in range(1, int(pdf_doc.page_count) + 1):
                page: Any = pdf_doc[page_number - 1]
                documents.extend(self._load_page(page, page_number, source))
        except DocumentLoadError:
            raise
        except Exception as error:  # pymupdf raises RuntimeError/ValueError on bad files
            raise DocumentLoadError(f"Could not parse PDF {source['filename']}: {error}") from error
        finally:
            if pdf_doc is not None:
                pdf_doc.close()

        self._log.info(
            "pdf_loaded",
            filename=source["filename"],
            documents=len(documents),
        )
        return documents

    # ---- per-page extraction ------------------------------------------------

    def _load_page(self, page: Any, page_number: int, source: SourceFile) -> list[Document]:
        """Extract tables and text from one page, in document order."""
        meta = self._page_meta(source, page_number)
        documents: list[Document] = []

        tables: Any = page.find_tables()
        table_bboxes: list[Any] = [pymupdf.Rect(table.bbox) for table in tables.tables]

        for index, table in enumerate(tables.tables):
            markdown = str(table.to_markdown(clean=False))
            if markdown.strip():
                documents.append(
                    self._document(
                        markdown.strip(),
                        {
                            **meta,
                            "kind": "table",
                            "element_index": index,
                            "rows": int(table.row_count),
                            "cols": int(table.col_count),
                        },
                    )
                )

        documents.extend(self._extract_text(page, table_bboxes, meta))

        if not documents:
            # No text layer and no tables -> a scan or purely visual page.
            # OCR it when enabled; otherwise log and skip.
            documents.extend(self._ocr_page(page, meta, source, page_number))

        return documents

    def _ocr_page(
        self,
        page: Any,
        meta: dict[str, Any],
        source: SourceFile,
        page_number: int,
    ) -> list[Document]:
        """Rasterize an image-only page and OCR it, if OCR is enabled.

        Degrades gracefully: a missing ``pytesseract`` package or
        ``tesseract`` binary logs a warning and yields no documents
        instead of failing the whole ingestion.
        """
        if not self._settings.ingest_enable_ocr:
            self._log.info("page_skipped_no_text", filename=source["filename"], page=page_number)
            return []

        try:
            import pytesseract
            from PIL import Image

            pixmap: Any = page.get_pixmap(dpi=self._settings.ingest_ocr_dpi)
            image = Image.open(io.BytesIO(pixmap.tobytes("png")))
            text = pytesseract.image_to_string(
                image,
                lang=self._settings.ingest_ocr_language,
            )
        except Exception as error:
            self._log.warning(
                "ocr_unavailable",
                filename=source["filename"],
                page=page_number,
                error=f"{type(error).__name__}: {error}",
            )
            return []

        text = text.strip()
        if not text:
            self._log.info(
                "page_ocr_empty",
                filename=source["filename"],
                page=page_number,
            )
            return []

        self._log.info(
            "page_ocr_done",
            filename=source["filename"],
            page=page_number,
            chars=len(text),
        )
        return [self._document(text, {**meta, "kind": "ocr"})]

    def _extract_text(
        self,
        page: Any,
        table_bboxes: list[Any],
        meta: dict[str, Any],
    ) -> list[Document]:
        """Join non-table text blocks into one reading-order document."""
        blocks: Any = page.get_text("blocks")
        kept: list[tuple[float, float, str]] = []
        for block in blocks:
            x0, y0, x1, y1, text = (
                float(block[0]),
                float(block[1]),
                float(block[2]),
                float(block[3]),
                str(block[4]),
            )
            if not text.strip():
                continue
            if _inside_any_table((x0, y0, x1, y1), table_bboxes):
                continue
            kept.append((y0, x0, text.strip()))

        if not kept:
            return []

        kept.sort(key=lambda item: (round(item[0], 1), item[1]))
        content = "\n".join(text for _y, _x, text in kept)
        return [self._document(content, {**meta, "kind": "text"})]

    # ---- helpers ------------------------------------------------------------

    def _page_meta(self, source: SourceFile, page_number: int) -> dict[str, Any]:
        """Standard metadata keys every document on a page carries."""
        return {
            "source": source["filename"],
            "file_type": source["file_type"],
            "page": page_number,
        }

    def _document(self, content: str, metadata: dict[str, Any]) -> Document:
        """Build one Document with a deterministic, re-ingest-safe ID."""
        return Document(
            id=document_id(metadata["source"], content, metadata.get("page")),
            content=content,
            metadata=metadata,
        )


def _inside_any_table(
    block: tuple[float, float, float, float],
    table_bboxes: list[Any],
) -> bool:
    """True when a text block lies mostly inside a table bbox."""
    block_rect: Any = pymupdf.Rect(*block)
    block_area = float(block_rect.width) * float(block_rect.height)
    if block_area <= 0:
        return False
    for bbox in table_bboxes:
        padded = _pad(bbox, _TABLE_BBOX_PAD)
        intersection: Any = block_rect & padded  # empty rect when disjoint
        if intersection.is_empty:
            continue
        overlap = float(intersection.width) * float(intersection.height)
        if overlap / block_area >= _TABLE_OVERLAP_SHARE:
            return True
    return False


def _pad(rect: Any, margin: float) -> Any:
    """Grow a rect by ``margin`` points on every side."""
    return pymupdf.Rect(
        rect.x0 - margin,
        rect.y0 - margin,
        rect.x1 + margin,
        rect.y1 + margin,
    )
```

## 8. Core runtime


### `src/project6_1/core/dependency/providers.py`

- **Issues:** 17 (P1)
- **What's in this file:** run_startup_health_checks(): llm / embed / vector_store / cache.

```python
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

    return statuses
```

### `src/project6_1/core/logging/setup.py`

- **Issues:** 20 (P1)
- **What's in this file:** redact_sensitive processor in the structlog chain.

```python
"""Structured logging setup using structlog (JSON for production, colored console for dev).

Includes a redaction processor: values bound under sensitive keys
(``api_key``, ``token``, ``secret``, ...) and secret-shaped substrings
inside messages (``sk-...`` keys, ``Bearer`` tokens) are replaced with
``[REDACTED]`` before any renderer sees them, so API keys and other
credentials can never leak into logs.
"""

from __future__ import annotations

import logging
import re
import sys
from typing import Any

import structlog

_LOGGER_NAME = "project6_1.llm"
_CONFIGURED = False

# Event-dict keys whose entire value must be redacted. Matched as
# substrings so compound keys (openai_api_key, auth_token) are covered.
_SENSITIVE_KEY_MARKERS = (
    "api_key",
    "apikey",
    "token",
    "secret",
    "password",
    "authorization",
    "credentials",
    "private_key",
)

# Secret-shaped substrings inside free-text values (error messages etc.).
_REDACT_PATTERNS = (
    re.compile(r"sk-or-v1-[A-Za-z0-9\-_]{8,}"),  # OpenRouter keys
    re.compile(r"sk-[A-Za-z0-9\-_]{16,}"),  # OpenAI-style keys
    re.compile(r"AKIA[0-9A-Z]{16}"),  # AWS access key ids
    re.compile(r"(?i)bearer\s+[A-Za-z0-9\-._~+/]+=*"),  # Bearer tokens
    re.compile(r"(?i)api[_-]?key[\"'=:\s]+[A-Za-z0-9\-_]{8,}"),  # key=... in messages
)

_REDACTED = "[REDACTED]"


def redact_sensitive(
    logger: Any,
    method_name: str,
    event_dict: dict[str, Any],
) -> dict[str, Any]:
    """Structlog processor: redact secrets from keys and string values."""
    for key, value in list(event_dict.items()):
        if any(marker in key.lower() for marker in _SENSITIVE_KEY_MARKERS):
            event_dict[key] = _REDACTED
        elif isinstance(value, str) and key not in ("error_type",):
            redacted = value
            for pattern in _REDACT_PATTERNS:
                redacted = pattern.sub(_REDACTED, redacted)
            event_dict[key] = redacted
    return event_dict


def configure_logging(
    *,
    level: str = "INFO",
    json_renderer: bool = True,
    stream: Any = None,
) -> None:
    """Configure structlog once per process with JSON or console formatting."""
    global _CONFIGURED
    if _CONFIGURED:
        return
    _CONFIGURED = True  # pyright: ignore[reportConstantRedefinition]

    logging.basicConfig(
        stream=stream or sys.stderr,
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(message)s",
        force=True,
    )

    renderer: Any
    if json_renderer:
        renderer = structlog.processors.JSONRenderer()
    else:
        renderer = structlog.dev.ConsoleRenderer()

    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            redact_sensitive,
            renderer,
        ],
        wrapper_class=structlog.make_filtering_bound_logger(
            getattr(logging, level.upper(), logging.INFO)
        ),
        logger_factory=structlog.PrintLoggerFactory(file=stream or sys.stderr),
        cache_logger_on_first_use=True,
    )


def get_logger(name: str = _LOGGER_NAME) -> Any:
    """Return a bound structlog logger, auto-configuring logging if not yet set up."""
    if not _CONFIGURED:
        configure_logging()
    return structlog.get_logger(name).bind()


def reset_logging_for_tests() -> None:
    """Reset the setup flag so tests can reconfigure logging cleanly."""
    global _CONFIGURED
    _CONFIGURED = False  # pyright: ignore[reportConstantRedefinition]
```

### `src/project6_1/core/resilience/retry.py`

- **Issues:** 18 (P1), 26 (P2)
- **What's in this file:** Commented-out code removed; retry semantics documented.

```python
"""Retry helper for async LLM calls using Tenacity with exponential backoff and jitter."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import TypeVar

import tenacity
from tenacity import (
    retry_if_exception_type,
    stop_after_attempt,
    wait_random_exponential,
)

from ..exceptions.llm import LLMConnectionError, LLMError, LLMRateLimitError

T = TypeVar("T")

# Only errors that might succeed on a later try are retried (rate limits
# and network drops). Auth errors and bad requests are never retried:
# repeating them just fails again and wastes quota.
_RETRYABLE: tuple[type[LLMError], ...] = (LLMRateLimitError, LLMConnectionError)


def _create_retry_decorator(
    *,
    max_attempts: int = 3,
    base_delay: float = 0.5,
    max_delay: float = 8.0,
    retryable: tuple[type[LLMError], ...] = _RETRYABLE,
) -> tenacity.AsyncRetrying:
    """Create a Tenacity retry controller using random exponential backoff for retryable errors."""
    return tenacity.AsyncRetrying(
        stop=stop_after_attempt(max_attempts),
        wait=wait_random_exponential(
            multiplier=base_delay,
            max=max_delay,
            exp_base=2,
        ),
        retry=retry_if_exception_type(retryable),
        # Raise the real LLM error when retries run out instead of Tenacity's
        # generic RetryError, so upstream handlers see the actual cause.
        reraise=True,
    )


async def with_retry[T](
    fn: Callable[[], Awaitable[T]],
    *,
    max_attempts: int = 3,
    base_delay: float = 0.5,
    max_delay: float = 8.0,
    retryable: tuple[type[LLMError], ...] = _RETRYABLE,
) -> T:
    """Run an async zero-argument function and automatically retry on transient LLM errors.

    Transient errors (rate limits, connection drops) are retried up to
    ``max_attempts`` with random exponential backoff. Non-retryable
    errors (auth, invalid request) propagate immediately, and the last
    error is re-raised as-is when attempts run out.
    """
    retryer = _create_retry_decorator(
        max_attempts=max_attempts,
        base_delay=base_delay,
        max_delay=max_delay,
        retryable=retryable,
    )

    return await retryer(fn)
```

### `src/project6_1/__init__.py`

- **Issues:** 17 (P1)
- **What's in this file:** main() runs the health checks (lazy imports, no cycles).

```python
"""Package entry point: run startup health checks for every dependency.

Imports are lazy (inside :func:`main`) so ``import project6_1`` stays
cheap and free of import cycles — the providers module pulls in every
adapter and the settings stack.
"""

from __future__ import annotations


def main() -> None:
    """Run the startup health checks and print one line per component."""
    import asyncio

    from .core.dependency.providers import run_startup_health_checks
    from .core.logging.setup import configure_logging

    configure_logging(json_renderer=False)
    statuses = asyncio.run(run_startup_health_checks())
    for component, status in sorted(statuses.items()):
        print(f"{component:>16}: {status}")


if __name__ == "__main__":
    main()
```

### `src/project6_1/__main__.py`

- **Issues:** 17 (P1), 21 (P2)
- **What's in this file:** NEW FILE — enables `python -m project6_1` (Docker CMD).

```python
"""Allow ``python -m project6_1`` to run the startup health checks."""

from project6_1 import main

main()
```

## 9. Tests


### `tests/unit/test_settings.py`

- **Issues:** 13 (P1)
- **What's in this file:** Replaces BOTH old test_settings.py and ttest_settings.py (delete ttest_settings.py); fixed the wrong default-provider assertion.

```python
"""Test AppSettings configuration loading and validation.

Merged from the former duplicate ``ttest_settings.py`` (which pytest
could not auto-discover due to its name).
"""

from __future__ import annotations

import pytest
from pydantic import SecretStr, ValidationError

from project6_1.core.config.settings import (
    AppSettings,
    LLMProviderEnum,
    get_settings,
    reset_settings_cache,
)
from project6_1.core.dependency.providers import DEFAULT_BASE_URLS, DEFAULT_MODELS


class TestAppSettingsDefaults:
    """Test default values in AppSettings."""

    def test_default_embed_provider_is_vercel(self) -> None:
        """Default embed provider should be VERCEL (see EMBED_PROVIDER default)."""
        settings = AppSettings(_env_file=None)  # type: ignore[call-arg]
        assert settings.embed_provider == LLMProviderEnum.VERCEL

    def test_default_llm_provider_is_gemini(self) -> None:
        """Default LLM provider should be GEMINI."""
        settings = AppSettings(_env_file=None)  # type: ignore[call-arg]
        assert settings.llm_provider == LLMProviderEnum.GEMINI

    def test_default_gemini_embedding_model(self) -> None:
        """Default Gemini embedding model should be gemini-embedding-001."""
        settings = AppSettings(_env_file=None)  # type: ignore[call-arg]
        assert settings.gemini_embedding_model == "gemini-embedding-001"

    def test_default_llm_max_retries(self) -> None:
        """Default max retries should be 3."""
        settings = AppSettings(_env_file=None)  # type: ignore[call-arg]
        assert settings.llm_max_retries == 3

    def test_api_keys_are_none_by_default(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """API keys should be None when not set in environment."""
        for key in ("GEMINI_API_KEY", "OPENAI_API_KEY", "COHERE_API_KEY"):
            monkeypatch.delenv(key, raising=False)
        settings = AppSettings(_env_file=None)  # type: ignore[call-arg]
        assert settings.gemini_api_key is None
        assert settings.openai_api_key is None
        assert settings.cohere_api_key is None

    def test_default_ingest_batch_size(self) -> None:
        """Default ingestion batch size should be 16."""
        settings = AppSettings(_env_file=None)  # type: ignore[call-arg]
        assert settings.ingest_batch_size == 16

    def test_default_app_env_is_dev(self) -> None:
        """Default environment profile should be dev (localhost allowed)."""
        settings = AppSettings(_env_file=None)  # type: ignore[call-arg]
        assert settings.app_env == "dev"


class TestAppSettingsWithValues:
    """Test AppSettings with explicit values."""

    def test_can_set_gemini_api_key(self) -> None:
        """Should accept a string API key and wrap it in SecretStr."""
        settings = AppSettings(_env_file=None, gemini_api_key="test-key-123")  # type: ignore[call-arg]
        assert isinstance(settings.gemini_api_key, SecretStr)
        assert settings.gemini_api_key.get_secret_value() == "test-key-123"

    def test_can_override_embed_provider(self) -> None:
        """Should allow overriding the embed provider."""
        settings = AppSettings(_env_file=None, embed_provider=LLMProviderEnum.OPENAI)  # type: ignore[call-arg]
        assert settings.embed_provider == LLMProviderEnum.OPENAI

    def test_can_set_custom_gemini_model(self) -> None:
        """Should allow custom Gemini embedding model."""
        settings = AppSettings(_env_file=None, gemini_embedding_model="custom-model")  # type: ignore[call-arg]
        assert settings.gemini_embedding_model == "custom-model"


class TestLLMProviderEnum:
    """Test LLMProviderEnum values."""

    def test_all_providers_exist(self) -> None:
        """All expected providers should be in the enum."""
        assert hasattr(LLMProviderEnum, "GEMINI")
        assert hasattr(LLMProviderEnum, "OPENAI")
        assert hasattr(LLMProviderEnum, "OPENROUTER")
        assert hasattr(LLMProviderEnum, "COHERE")
        assert hasattr(LLMProviderEnum, "VERCEL")
        assert hasattr(LLMProviderEnum, "FAKE")

    def test_gemini_value(self) -> None:
        """GEMINI enum value should be lowercase 'gemini'."""
        assert LLMProviderEnum.GEMINI.value == "gemini"


class TestGetSettings:
    """Test the cached get_settings function."""

    def test_get_settings_returns_appsettings(self) -> None:
        """get_settings should return an AppSettings instance."""
        settings = get_settings()
        assert isinstance(settings, AppSettings)

    def test_get_settings_is_cached(self) -> None:
        """Multiple calls should return the same instance."""
        s1 = get_settings()
        s2 = get_settings()
        assert s1 is s2

    def test_reset_settings_cache_clears_cache(self) -> None:
        """reset_settings_cache should allow creating a new instance."""
        reset_settings_cache()
        s2 = get_settings()
        # After reset, they might be different instances
        # (depends on whether env changed)
        assert isinstance(s2, AppSettings)


def test_default_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in ("LLM_PROVIDER", "LLM_MODEL", "LLM_TEMPERATURE", "OPENAI_API_KEY"):
        monkeypatch.delenv(key, raising=False)

    # `_env_file` is a real pydantic-settings v2 init kwarg used to disable
    # .env loading in tests; the runtime stubs expose it but the type stubs
    # Pylance ships do not, so the call is annotated to suppress the warning.
    settings = AppSettings(_env_file=None)  # type: ignore[call-arg]
    assert settings.llm_provider == LLMProviderEnum.GEMINI
    assert settings.llm_model == "gpt-4o-mini"
    assert settings.llm_temperature == 0.0
    assert settings.llm_max_tokens is None
    assert settings.openai_api_key is None
    assert settings.openai_base_url == DEFAULT_BASE_URLS[LLMProviderEnum.OPENAI]


def test_env_overrides_and_secret_str(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "openrouter")
    monkeypatch.setenv("LLM_MODEL", "openrouter/auto")
    monkeypatch.setenv("LLM_TEMPERATURE", "0.7")
    monkeypatch.setenv("LLM_MAX_TOKENS", "512")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test-secret-key")

    settings = AppSettings(_env_file=None)  # type: ignore[call-arg]
    assert settings.llm_provider == LLMProviderEnum.OPENROUTER
    assert settings.llm_model == "openrouter/auto"
    assert settings.llm_temperature == 0.7
    assert settings.llm_max_tokens == 512
    assert settings.openrouter_api_key is not None
    assert settings.openrouter_api_key.get_secret_value() == "sk-test-secret-key"
    assert "sk-test-secret-key" not in str(settings.openrouter_api_key)


def test_invalid_provider_raises_validation_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "invalid-provider")

    with pytest.raises(ValidationError):
        AppSettings(_env_file=None)  # type: ignore[call-arg]


def test_get_settings_caches_and_reset_clears(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_MODEL", "model-v1")
    first = get_settings()
    assert first.llm_model == "model-v1"

    monkeypatch.setenv("LLM_MODEL", "model-v2")
    assert get_settings() is first
    assert get_settings().llm_model == "model-v1"

    reset_settings_cache()
    refreshed = get_settings()
    assert refreshed is not first
    assert refreshed.llm_model == "model-v2"


def test_default_models_exist_for_all_providers() -> None:
    for provider in LLMProviderEnum:
        assert provider in DEFAULT_MODELS
        assert provider in DEFAULT_BASE_URLS
```

### `tests/unit/test_provider_failures.py`

- **Issues:** 29 (P2)
- **What's in this file:** NEW FILE — error-path tests.

```python
"""Failure-path tests: unknown providers, missing keys, auth errors, redaction.

Covers the error scenarios of the provider factories (issues: no
validation before instantiation, misleading exception types, sensitive
data in logs) plus the new embedding cache layer.
"""

from __future__ import annotations

import pytest

from project6_1.core.config.settings import AppSettings, LLMProviderEnum
from project6_1.core.exceptions.base import APIKeyMissingError, ConfigError
from project6_1.core.exceptions.llm import LLMAuthError, LLMError, LLMProviderError
from project6_1.core.exceptions.vector_store import VectorStoreProviderError
from project6_1.domains.infrastructure.embed.cached_embed import CachedEmbed
from project6_1.domains.infrastructure.embed.factory import build_embed
from project6_1.domains.infrastructure.llm.builder import build_provider
from project6_1.domains.infrastructure.llm.factory import LLM_REGISTRY, build_llm
from project6_1.domains.infrastructure.vector_store.factory import build_vector_store
from project6_1.domains.interfaces.embed.base import BaseEmbed, EmbedRequest


def make_settings(**overrides: object) -> AppSettings:
    """Settings with no .env loading so tests are hermetic."""
    return AppSettings(_env_file=None, **overrides)  # type: ignore[call-arg]


# ---- LLM factory -------------------------------------------------------------


def test_llm_registry_covers_every_enum_value() -> None:
    """Every provider in LLMProviderEnum must be buildable."""
    enum_values = {provider.value for provider in LLMProviderEnum}
    assert enum_values == set(LLM_REGISTRY), (
        f"registry {sorted(LLM_REGISTRY)} does not cover enum {sorted(enum_values)}"
    )


def test_unknown_llm_provider_raises_llm_provider_error() -> None:
    with pytest.raises(LLMProviderError, match="unknown LLM provider"):
        build_provider(
            registry=LLM_REGISTRY,
            provider="does-not-exist",
            kind="LLM",
            api_key_path=None,
            error=LLMProviderError,
            settings=None,
        )


def test_unknown_provider_via_env_fails_settings_validation() -> None:
    """A bogus LLM_PROVIDER value is rejected by pydantic before the factory."""
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        AppSettings(_env_file=None, llm_provider="does-not-exist")  # type: ignore[call-arg]


def test_llm_without_api_key_raises_api_key_missing() -> None:
    settings = make_settings(llm_provider=LLMProviderEnum.OPENAI, openai_api_key=None)
    with pytest.raises(APIKeyMissingError, match="openai"):
        build_llm(settings)


async def test_fake_llm_needs_no_key_and_echoes() -> None:
    settings = make_settings(llm_provider=LLMProviderEnum.FAKE)
    llm = build_llm(settings)
    reply = await llm.generate([{"role": "user", "content": "hello"}])
    assert "hello" in reply


# ---- embed factory ------------------------------------------------------------


def test_chat_only_provider_rejected_for_embeddings() -> None:
    """'fake' is a valid LLM provider but has no embed adapter."""
    settings = make_settings(embed_provider=LLMProviderEnum.FAKE)
    with pytest.raises(LLMProviderError, match="not registered"):
        build_embed(settings)


def test_embed_without_api_key_raises_api_key_missing() -> None:
    settings = make_settings(embed_provider=LLMProviderEnum.OPENROUTER, openrouter_api_key=None)
    with pytest.raises(APIKeyMissingError, match="openrouter"):
        build_embed(settings)


# ---- vector store factory ------------------------------------------------------


def test_unknown_vector_store_provider_raises_vector_store_error() -> None:
    """Vector store failures must not raise an LLM-flavoured exception."""
    settings = make_settings(vector_store_provider="pinecone-unknown")
    with pytest.raises(VectorStoreProviderError, match="vector store"):
        build_vector_store(settings)


def test_vector_store_provider_error_is_not_llm_error() -> None:
    settings = make_settings(vector_store_provider="nope")
    with pytest.raises(VectorStoreProviderError) as exc_info:
        build_vector_store(settings)
    assert not isinstance(exc_info.value, LLMError)


# ---- LLM error mapping ---------------------------------------------------------


def test_auth_error_mapping_from_raw_provider_exception() -> None:
    mapped = LLMError.from_provider_error(
        RuntimeError("Error code: 401 - invalid api key"),
        provider="openai",
    )
    assert isinstance(mapped, LLMAuthError)
    assert mapped.provider == "openai"


# ---- production profile validator ------------------------------------------------


def test_production_env_with_localhost_urls_is_rejected() -> None:
    with pytest.raises(ConfigError, match="APP_ENV"):
        make_settings(app_env="prod")  # default QDRANT_URL/REDIS_URL are localhost


def test_production_env_with_real_urls_is_accepted() -> None:
    settings = make_settings(
        app_env="prod",
        qdrant_url="https://qdrant.example.com:6333",
        redis_url="rediss://default:pass@cache.example.com:6379/0",
    )
    assert settings.app_env == "prod"


def test_dev_env_allows_localhost_defaults() -> None:
    settings = make_settings(app_env="dev")
    assert settings.qdrant_url.startswith("http://localhost")


# ---- embedding cache layer -------------------------------------------------------


class CountingEmbed(BaseEmbed):
    """Fake embed that records every real provider call."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    async def generate_embedding(self, request: EmbedRequest) -> list[float]:
        self.calls.append(request["text"])
        return [float(len(request["text"])), 1.0]


async def test_cached_embed_skips_repeated_text() -> None:
    inner = CountingEmbed()
    cached = CachedEmbed(inner, max_entries=8)

    first = await cached.generate_embedding({"text": "same text"})
    second = await cached.generate_embedding({"text": "same text"})
    await cached.generate_embedding({"text": "other text"})

    assert first == second
    assert inner.calls == ["same text", "other text"]  # only one embed per text
    assert cached.stats()["hits"] == 1
    assert cached.stats()["misses"] == 2


async def test_cached_embed_evicts_least_recently_used() -> None:
    inner = CountingEmbed()
    cached = CachedEmbed(inner, max_entries=2)

    await cached.generate_embedding({"text": "a"})
    await cached.generate_embedding({"text": "b"})
    await cached.generate_embedding({"text": "c"})  # evicts "a"
    await cached.generate_embedding({"text": "a"})  # miss -> re-embed

    assert inner.calls.count("a") == 2
    assert cached.stats()["entries"] == 2


# ---- log redaction ---------------------------------------------------------------


def test_sensitive_keys_are_redacted() -> None:
    from project6_1.core.logging.setup import redact_sensitive

    event = redact_sensitive(
        None,
        "info",
        {"api_key": "sk-or-v1-abcdef123456", "provider": "openai"},
    )
    assert event["api_key"] == "[REDACTED]"
    assert event["provider"] == "openai"


def test_secret_shaped_values_in_messages_are_redacted() -> None:
    from project6_1.core.logging.setup import redact_sensitive

    event = redact_sensitive(
        None,
        "info",
        {"error": "401 for key sk-or-v1-abcdef1234567890"},
    )
    assert "sk-or-v1" not in event["error"]
    assert "[REDACTED]" in event["error"]


# ---- health checks ----------------------------------------------------------------


async def test_startup_health_checks_report_every_component() -> None:
    from project6_1.core.dependency.providers import run_startup_health_checks

    settings = make_settings(cache_enabled=False, llm_provider=LLMProviderEnum.FAKE)
    statuses = await run_startup_health_checks(settings)

    assert set(statuses) == {"llm", "embed", "vector_store", "semantic_cache"}
    # The fake LLM needs no key, so it reports ok; Qdrant isn't running
    # here, so it degrades to a failed status instead of raising.
    assert statuses["llm"] == "ok"
    assert statuses["semantic_cache"] == "disabled"
    assert "failed" in statuses["vector_store"]
```

### `tests/integration/test_integration_pipeline.py`

- **Issues:** 14 (P1)
- **What's in this file:** NEW FILE — upload → index → search integration suite.

```python
"""Integration tests: full Upload -> Index -> Search pipeline.

These exercise the real IngestionService wiring (staging, loading,
splitting, ID conversion, batching) against lightweight fakes for the
embed provider and vector store, so they run offline and fast.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest

from project6_1.core.config.settings import AppSettings
from project6_1.core.exceptions.ingestion import IndexingError
from project6_1.domains.infrastructure.ingestion.service import IngestionService
from project6_1.domains.interfaces.embed.base import BaseEmbed, EmbedRequest
from project6_1.domains.interfaces.vector_store.base import (
    BaseVectorStore,
    SearchQuery,
    SearchResult,
    VectorDocument,
)


class HashEmbed(BaseEmbed):
    """Deterministic fake embedding: vector shape depends on the text."""

    def __init__(self, dim: int = 8) -> None:
        self.dim = dim
        self.calls: list[str] = []

    async def generate_embedding(self, request: EmbedRequest) -> list[float]:
        self.calls.append(request["text"])
        seed = sum(ord(ch) for ch in request["text"])
        return [((seed >> i) & 1) * 1.0 + 0.1 for i in range(self.dim)]


class MemoryVectorStore(BaseVectorStore):
    """Minimal in-memory vector store with upsert/search/delete."""

    def __init__(self) -> None:
        self.points: dict[str, VectorDocument] = {}
        self.upsert_calls: list[list[VectorDocument]] = []
        self.deleted_ids: list[list[str]] = []
        self.fail_next_upsert_on_batch: int | None = None

    async def upsert(self, documents: list[VectorDocument]) -> None:
        if (
            self.fail_next_upsert_on_batch is not None
            and len(self.upsert_calls) == self.fail_next_upsert_on_batch
        ):
            self.fail_next_upsert_on_batch = None
            raise RuntimeError("simulated qdrant outage")
        self.upsert_calls.append(list(documents))
        for doc in documents:
            self.points[doc["id"]] = doc

    async def search(self, query: SearchQuery) -> list[SearchResult]:
        # Real cosine scoring so the pipeline's search half is meaningful.
        import numpy as np

        qv = np.asarray(query["query_embedding"], dtype=np.float32)
        scored: list[tuple[float, VectorDocument]] = []
        for doc in self.points.values():
            dv = np.asarray(doc["embedding"], dtype=np.float32)
            denom = float(np.linalg.norm(qv) * np.linalg.norm(dv))
            score = float(np.dot(qv, dv) / denom) if denom else 0.0
            scored.append((score, doc))
        scored.sort(key=lambda item: -item[0])
        return [
            SearchResult(
                id=doc["id"],
                score=score,
                text=doc["text"],
                metadata=doc["metadata"],
            )
            for score, doc in scored[: query["top_k"]]
        ]

    async def delete(self, ids: list[str]) -> None:
        self.deleted_ids.append(list(ids))
        for point_id in ids:
            self.points.pop(point_id, None)


@pytest.fixture()
def settings(tmp_path: Path) -> Iterator[AppSettings]:
    # Small chunk size (splitter clamps to >= 50) so multi-paragraph
    # documents really split into many chunks.
    yield AppSettings(  # type: ignore[call-arg]
        _env_file=None,
        ingest_upload_dir=str(tmp_path / "uploads"),
        ingest_chunk_size=50,
        ingest_chunk_overlap=0,
    )


def make_service(settings: AppSettings) -> tuple[IngestionService, HashEmbed, MemoryVectorStore]:
    embed = HashEmbed()
    store = MemoryVectorStore()
    service = IngestionService(settings, embed=embed, vector_store=store)
    return service, embed, store


def paragraph(i: int) -> str:
    """One ~80-char paragraph the splitter will not merge with its neighbours."""
    return f"Chapter {i} covers the buffer preparation protocol used in lab {i} this week."


# ---- happy path --------------------------------------------------------------


async def test_upload_index_search_end_to_end(settings: AppSettings) -> None:
    service, embed, store = make_service(settings)
    document = "\n\n".join(paragraph(i) for i in range(8))

    result = await service.ingest_and_index(document.encode(), filename="protocol.txt")

    # Upload: file staged inside the configured upload dir.
    assert len(result["files"]) == 1
    staged = Path(result["files"][0]["path"])
    assert staged.parent == Path(settings.ingest_upload_dir)
    assert staged.exists()

    # Index: every chunk embedded exactly once and upserted.
    assert len(result["chunks"]) > 1, "document should split into several chunks"
    assert len(store.points) == len(result["chunks"])
    assert len(embed.calls) == len(result["chunks"])
    for point_id in store.points:
        uuid.UUID(point_id)  # Qdrant requires UUID-shaped point IDs
    for batch in store.upsert_calls:
        assert batch  # batches are never empty

    # Search: re-embedding a chunk's text retrieves exactly that chunk.
    target = result["chunks"][2]
    hits = await store.search(
        SearchQuery(
            query_embedding=await embed.generate_embedding({"text": target["text"]}),
            top_k=3,
            filter=None,
        )
    )
    assert hits
    assert hits[0]["text"] == target["text"]
    assert hits[0]["metadata"]["source"] == "protocol.txt"


async def test_ingest_batch_size_settings_are_honored(settings: AppSettings) -> None:
    settings.ingest_batch_size = 2
    service, _embed, store = make_service(settings)
    document = "\n\n".join(paragraph(i) for i in range(10))

    result = await service.ingest_and_index(document.encode(), filename="batched.txt")

    chunks = len(result["chunks"])
    assert chunks >= 5
    assert len(store.upsert_calls) == -(-chunks // 2)  # ceil(chunks / batch)
    assert all(len(batch) <= 2 for batch in store.upsert_calls)
    assert sum(len(batch) for batch in store.upsert_calls) == chunks


# ---- failure paths -----------------------------------------------------------


async def test_index_failure_rolls_back_upserted_batches(settings: AppSettings) -> None:
    store = MemoryVectorStore()
    service = IngestionService(settings, embed=HashEmbed(), vector_store=store)
    store.fail_next_upsert_on_batch = 1  # second batch upsert fails
    settings.ingest_batch_size = 2
    document = "\n\n".join(paragraph(i) for i in range(10))

    with pytest.raises(IndexingError):
        await service.ingest_and_index(document.encode(), filename="rollback.txt")

    # The first (successful) batch was deleted; nothing remains indexed.
    assert len(store.deleted_ids) == 1
    first_batch_ids = [doc["id"] for doc in store.upsert_calls[0]]
    assert store.deleted_ids[0] == first_batch_ids
    assert store.points == {}


async def test_rollback_failure_does_not_mask_original_error(settings: AppSettings) -> None:
    class BrokenDeleteStore(MemoryVectorStore):
        async def delete(self, ids: list[str]) -> None:
            raise RuntimeError("delete endpoint down")

    store = BrokenDeleteStore()
    service = IngestionService(settings, embed=HashEmbed(), vector_store=store)
    store.fail_next_upsert_on_batch = 1
    settings.ingest_batch_size = 2
    document = "\n\n".join(paragraph(i) for i in range(10))

    with pytest.raises(IndexingError, match="simulated qdrant outage"):
        await service.ingest_and_index(document.encode(), filename="double.txt")


# ---- metadata consistency ----------------------------------------------------


async def test_chunk_metadata_flows_into_search_results(settings: AppSettings) -> None:
    service, _embed, store = make_service(settings)

    await service.ingest_and_index(b"Single paragraph about refund policy.", filename="policy.md")

    assert store.points
    doc = next(iter(store.points.values()))
    assert doc["metadata"]["source"] == "policy.md"
    assert doc["metadata"]["file_type"] == "md"
    assert "parent_document_id" in doc["metadata"]
```

### `tests/unit/test_ingestion_service.py`

- **Issues:** 9 (P0), 15 (P1)
- **What's in this file:** Three new security tests appended at the end of the file (keep everything already there).

```python
def test_stage_rejects_spoofed_pdf_extension(tmp_path: Path) -> None:
    """A binary renamed to .pdf must fail the magic-byte check."""
    with pytest.raises(UnsupportedFileTypeError, match="signature"):
        stage_upload(
            b"MZ\x90\x00\x03\x00\x00\x00\x04\x00\x00\x00\xff\xff not a pdf",
            filename="report.pdf",
            settings=make_settings(tmp_path),
        )


def test_stage_accepts_real_pdf_signature(tmp_path: Path) -> None:
    """Genuine PDF content passes the signature check."""
    staged = stage_upload(
        b"%PDF-1.4\n1 0 obj\n<<>>\nendobj\ntrailer\n%%EOF",
        filename="report.pdf",
        settings=make_settings(tmp_path),
    )
    assert staged[0]["file_type"] == "pdf"
    assert Path(staged[0]["path"]).exists()


def test_stage_sanitizes_path_traversal_filename(tmp_path: Path) -> None:
    """A traversal filename must never write outside the upload directory."""
    settings = make_settings(tmp_path)
    staged = stage_upload(
        b"%PDF-1.4 traversal test",
        filename="../../etc/evil.pdf",
        settings=settings,
    )
    staged_path = Path(staged[0]["path"])
    assert staged_path.parent == Path(settings.ingest_upload_dir)
    assert ".." not in staged_path.name
    assert staged_path.name.endswith("evil.pdf")
```

### `tests/unit/test_ingestion_loaders.py`

- **Issues:** 10 (P0)
- **What's in this file:** The old test_pdf_skips_image_only_page is REPLACED by these two (OCR enabled vs disabled).

```python
def test_pdf_ocrs_image_only_page_when_enabled(pdf_with_all_elements: Path) -> None:
    """The scanned page has no text layer -> recovered via OCR (kind='ocr')."""
    from project6_1.core.config.settings import AppSettings

    settings = AppSettings(_env_file=None, ingest_enable_ocr=True)  # type: ignore[call-arg]
    docs = PdfLoader(settings).load(make_source(pdf_with_all_elements))

    kinds = [d["metadata"]["kind"] for d in docs]
    assert "ocr" in kinds

    ocr_doc = next(d for d in docs if d["metadata"]["kind"] == "ocr")
    assert ocr_doc["metadata"]["page"] == 3
    # The scanned text is recovered (OCR output may vary slightly).
    assert "delivery note" in ocr_doc["content"].lower()


def test_pdf_skips_image_only_page_when_ocr_disabled(pdf_with_all_elements: Path) -> None:
    """With INGEST_ENABLE_OCR=false the scanned page is skipped, not an error."""
    from project6_1.core.config.settings import AppSettings

    settings = AppSettings(_env_file=None, ingest_enable_ocr=False)  # type: ignore[call-arg]
    docs = PdfLoader(settings).load(make_source(pdf_with_all_elements))

    kinds = [d["metadata"]["kind"] for d in docs]
    assert "image" not in kinds and "ocr" not in kinds
    # Only the two pages with a text layer produce documents.
    assert {d["metadata"]["page"] for d in docs} == {1, 2}
    assert all("delivery note" not in d["content"] for d in docs)
```

### `tests/unit/test_base.py`

- **Issues:** 30 (P2)
- **What's in this file:** One-line import rename only.

```python
# OLD
from project6_1.domains.infrastructure.embed._base import BaseLangChainEmbed

# NEW
from project6_1.domains.infrastructure.embed.base import BaseLangChainEmbed
```

### `tests/unit/test_reranker.py`

- **Issues:** 30 (P2)
- **What's in this file:** One-line import rename only.

```python
# OLD
from project6_1.domains.infrastructure.reranker._base import BaseLangChainReranker

# NEW
from project6_1.domains.infrastructure.reranker.base import BaseLangChainReranker
```

## 10. Deployment, CI & docs


### `Dockerfile`

- **Issues:** 21 (P2)
- **What's in this file:** NEW FILE — uv multi-stage build with tesseract.

```dockerfile
# Multi-stage build: install uv, sync locked dependencies, run the app.
FROM python:3.12-slim AS builder

# uv is used for fast, lockfile-exact installs.
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app

# Install dependencies first (cached layer), then the project itself.
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN uv sync --frozen --no-dev --all-extras

# ---- runtime image ------------------------------------------------------------
FROM python:3.12-slim

# tesseract enables OCR of scanned PDF pages (INGEST_ENABLE_OCR=true);
# remove this layer if you ingest only digital PDFs.
RUN apt-get update \
    && apt-get install -y --no-install-recommends tesseract-ocr \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY --from=builder /app/.venv /app/.venv
COPY --from=builder /app/src /app/src

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1

# Startup health checks: verify Qdrant / Redis / LLM / embed wiring.
CMD ["python", "-m", "project6_1"]
```

### `docker-compose.yml`

- **Issues:** 21 (P2)
- **What's in this file:** NEW FILE — Qdrant + Redis Stack (RediSearch) + app + test runner.

```yaml
# Local / staging deployment: Qdrant + Redis (with RediSearch for fast
# cache lookups) + the app. Copy example.env to .env and fill in provider
# keys before running `docker compose up`.
#
# The app image currently runs the startup health checks (python -m
# project6_1) and exits — swap `command:` for your API server once the
# interface layer exposes one.

services:
  qdrant:
    image: qdrant/qdrant:latest
    ports:
      - "6333:6333"
      - "6334:6334"
    volumes:
      - qdrant_data:/qdrant/storage
    restart: unless-stopped

  redis:
    # redis-stack-server ships the RediSearch module, so the semantic
    # cache can use KNN vector search instead of the bounded-scan
    # fallback (plain `redis` works too — just slower lookups).
    image: redis/redis-stack-server:latest
    ports:
      - "6379:6379"
    volumes:
      - redis_data:/data
    healthcheck:
      test: ["CMD-SHELL", "redis-cli ping | grep PONG"]
      interval: 5s
      timeout: 3s
      retries: 10
    restart: unless-stopped

  app:
    build: .
    env_file:
      # required: false so `docker compose run tests` works without a .env
      - path: .env
        required: false
    environment:
      APP_ENV: "dev"
      # Point the app at the compose services, not localhost.
      QDRANT_URL: "http://qdrant:6333"
      REDIS_URL: "redis://redis:6379/0"
    depends_on:
      redis:
        condition: service_healthy
      qdrant:
        condition: service_started
    volumes:
      - ./uploads:/app/uploads

  # One-off test runner: `docker compose run --rm tests`
  tests:
    build: .
    profiles: ["tests"]
    environment:
      APP_ENV: "dev"
      QDRANT_URL: "http://qdrant:6333"
      REDIS_URL: "redis://redis:6379/0"
    depends_on:
      redis:
        condition: service_healthy
      qdrant:
        condition: service_started
    command: ["python", "-m", "pytest", "tests", "-q"]

volumes:
  qdrant_data:
  redis_data:
```

### `.github/workflows/ci.yml`

- **Issues:** 22 (P2)
- **What's in this file:** NEW FILE — ruff, pyright, pytest with coverage.

```yaml
name: CI

on:
  push:
    branches: [main]
  pull_request:

jobs:
  lint:
    name: Ruff (lint + format)
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: astral-sh/setup-uv@v5
        with:
          python-version: "3.12"
      - name: Install dependencies
        run: uv sync --all-extras
      - name: Ruff lint
        run: uv run ruff check src tests
      - name: Ruff format check
        run: uv run ruff format --check src tests

  typecheck:
    name: Pyright (strict)
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: astral-sh/setup-uv@v5
        with:
          python-version: "3.12"
      - name: Install dependencies
        run: uv sync --all-extras
      - name: Pyright
        run: uv run pyright

  test:
    name: Pytest (unit + integration)
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: astral-sh/setup-uv@v5
        with:
          python-version: "3.12"
      - name: Install dependencies
        run: uv sync --all-extras
      - name: Run tests
        run: uv run pytest tests -q --cov=src/project6_1 --cov-report=term-missing
```

### `README.md`

- **Issues:** 25 (P2)
- **What's in this file:** Accurate provider list; selection-vs-failover clarified.

````markdown
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)
[![License](https://img.shields.io/badge/license-Apache%202.0-green.svg)](LICENSE)

## Key Features

- **Hexagonal Architecture:** Strict separation of business logic (Domain) from external services (Infrastructure) using Ports & Adapters.
- **Multi-Provider Support (pluggable adapters):** One registry-driven adapter per provider — `fake`, `openai`, `openrouter`, `gemini`, `cohere`, `vercel` — selected via `LLM_PROVIDER` / `EMBED_PROVIDER` in `.env`. Selection is per-process configuration, **not** automatic failover between providers at runtime; retries within a provider (rate limits, connection drops) are handled by the resilience layer.
- **RAG Ingestion Pipeline:** Upload → load (PDF tables/text, DOCX, CSV/JSON/HTML, with optional OCR of scanned pages) → split → embed → index into Qdrant, with batch-level rollback when indexing fails.
- **Semantic Caching:** Redis-backed cache with RediSearch KNN vector search when the module is available, and a bounded-scan fallback on module-free plans.
- **Observability:** Structured logging (structlog) with automatic redaction of API keys and tokens, latency tracking, and startup health checks for Qdrant, Redis and the configured providers.
- **Strict Type Safety:** Enforced via `pyright` in strict mode and comprehensive type hints.

## Tech Stack

| Component | Technology |
| :--- | :--- |
| **Language** | Python 3.12+ |
| **Package Manager** | `uv`  |
| **Vector Database** | Qdrant |
| **Semantic Cache** | Redis / Redis Cloud (RediSearch optional) |
| **LLM Providers** | Gemini, OpenAI, OpenRouter, Vercel AI Gateway, Cohere (adapter-based; `fake` for tests) |
| **Type Checking** | Pyright (Strict Mode) |
| **Linting/Formatting** | Ruff |

## Quick Start

### Prerequisites
- macOS or Linux with `make` installed.
- No prior Python or `uv` installation required—`make setup` handles everything.

### 1. Clone and Bootstrap
```bash
git clone https://github.com/imranshahadat/llm-fabric
cd llm-fabric
cp example.env .env   # fill in the provider keys you use
make setup
make verify    # Ensure everything is configured correctly
make test      # Run the test suite
make pyright   # Run strict type checking
make run       # Start the application
```

### 2. Docker (optional)

```bash
docker compose up        # Qdrant + Redis + app health checks
docker compose run --rm tests   # run the test suite inside Docker
```

## Environment Profiles

`APP_ENV` selects the deployment profile: `dev` (default) allows localhost
defaults for Qdrant/Redis; `staging` and `prod` refuse to start until
`QDRANT_URL` and `REDIS_URL` point at real services.
````

### `pyproject.toml`

- **Issues:** 24 (P2), 30 (P2)
- **What's in this file:** Two edits only: the vercel extra rename and the tests ASYNC240 ignore.

```toml
# 1) extras: vercel_ai -> vercel
vercel = ["langchain-openai>=1.8.3", "openai>=1.50"]

# 2) per-file ignores, append the tests line
[tool.ruff.lint.per-file-ignores]
"injection/**" = ["S", "D"]
"examples/**" = ["S", "D"]
# Async tests may inspect staged files on disk between awaits.
"tests/**" = ["ASYNC240"]
```

### `rename map: infrastructure _base.py / _builder.py -> base.py / builder.py`

- **Issues:** 30 (P2)
- **What's in this file:** Seven files renamed (git mv keeps history); imports updated in 15 files.

```bash
# rename the files (use git mv in your repo so history follows)
cd src/project6_1/domains/infrastructure
for f in reranker/_base.py reranker/_builder.py vector_store/_builder.py \
         embed/_base.py embed/_builder.py llm/_base.py llm/_builder.py; do
  git mv "$f" "${f/_base/base}"; git mv "$f" "${f/_builder/builder}"
done

# update the relative imports (verbatim what the delivered repo uses)
sed -i 's/from \._base import/from .base import/' \
  reranker/cohere_rerank.py embed/gemini_embed.py embed/openrouter_embed.py \
  embed/cohere_embed.py embed/vercel_embed.py llm/novitia_chat.py \
  llm/cohere_chat.py llm/vercel_chat.py llm/openai_chat.py llm/gemini_chat.py \
  llm/openrouter_chat.py
sed -i 's/from \._builder import/from .builder import/' \
  reranker/factory.py vector_store/factory.py embed/factory.py llm/factory.py
sed -i 's/\.infrastructure\.reranker\._base import/.infrastructure.reranker.base import/' tests/unit/test_reranker.py
sed -i 's/\.infrastructure\.embed\._base import/.infrastructure.embed.base import/' tests/unit/test_base.py

# vercel_ai extra name referenced in one error message
sed -i 's/uv sync --extra vercel_ai/uv sync --extra vercel/' embed/vercel_embed.py
```

## Issue → file index

| # | Priority | Category | Where the fix lives |
|---|----------|----------|---------------------|
| 1 | P0 | Config | core/config/settings.py + example.env |
| 2 | P0 | LLM factory | llm/factory.py + new openai_chat.py / cohere_chat.py / fake_chat.py |
| 3 | P0 | Embed factory | embed/factory.py |
| 4 | P0 | Vector store | core/exceptions/vector_store.py + vector_store/factory.py |
| 5 | P0 | Env file | example.env |
| 6 | P0 | Redis cache | cache/redis_cache.py (+ settings.py) |
| 7 | P0 | Ingestion | ingestion/service.py + core/exceptions/ingestion.py |
| 8 | P0 | Ingestion | ingestion/shared.py + ingestion/service.py |
| 9 | P0 | Ingestion upload | ingestion/upload.py (+ test_ingestion_service.py) |
| 10 | P0 | PDF OCR | ingestion/pdf_loader.py (+ test_ingestion_loaders.py) |
| 11 | P1 | Exceptions | core/exceptions/llm.py — verified, already correct |
| 12 | P1 | Vector store | vector_store/qdrant_store.py |
| 13 | P1 | Tests | tests/unit/test_settings.py (delete ttest_settings.py) |
| 14 | P1 | Tests | tests/integration/test_integration_pipeline.py (new) |
| 15 | P1 | Ingestion upload | ingestion/upload.py (+ test_ingestion_service.py) |
| 16 | P1 | Ingestion | core/config/settings.py + ingestion/service.py |
| 17 | P1 | Health | core/dependency/providers.py + __init__.py + __main__.py |
| 18 | P1 | Dead code | llm/factory.py, retry.py, .DS_Store removals, .gitignore |
| 19 | P1 | Settings | core/config/settings.py |
| 20 | P1 | Logging | core/logging/setup.py |
| 21 | P2 | Deployment | Dockerfile + docker-compose.yml (new) |
| 22 | P2 | CI/CD | .github/workflows/ci.yml (new) |
| 23 | P2 | Embedding cache | embed/cached_embed.py (new) + embed/factory.py + settings.py |
| 24 | P2 | Types | llm/builder.py + pyproject.toml |
| 25 | P2 | README | README.md |
| 26 | P2 | Retry | core/resilience/retry.py |
| 27 | P2 | Env file | example.env |
| 28 | P2 | Metadata filter | vector_store/qdrant_store.py |
| 29 | P2 | Tests | tests/unit/test_provider_failures.py (new) |
| 30 | P2 | Naming | 7 file renames + pyproject.toml + test imports |

## Already-fine / verify-only items
- **Issue 11:** `LLMProviderError` already inherits from `LLMError` in the current code (`core/exceptions/llm.py`) — verified, no change needed.
- **`.gitignore`:** `.DS_Store` and `.venv/` were appended at the end of the file (issue 18).
- **`.DS_Store` files:** 8 deleted from the tree (issue 18).
- **`uv.lock`:** regenerated by `uv sync --all-extras` during verification.


---
*Generated from the delivered tree `llm-fabric-fixed/` — 30 full-file sections + snippet sections. No code changed; this guide only documents where each fix lives.*
