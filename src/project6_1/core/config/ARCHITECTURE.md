# `src/project6_1/core/config/` — Application Configuration

## Purpose
Central single source of truth for all runtime configuration loaded from `.env` and environment variables via `pydantic-settings`. Enforces type validation, secret masking (`SecretStr`), deployment-profile safety (`APP_ENV`), and live `.env` reload via file `mtime` tracking.

## File-by-File Breakdown

### `settings.py`
| Symbol | Signature / Type | Role |
| :--- | :--- | :--- |
| `BASE_DIR`, `ENV_FILE` | `Path` (`parents[3]`, `BASE_DIR / ".env"`) | Locates `.env` relative to the repository root. |
| `REDACTION_PLACEHOLDER` | `"***REDACTED***"` | Mask string substituted for `SecretStr` fields by `model_dump()` / `redacted_dict()`. |
| `_PRODUCTION_ENVS`, `_LOCAL_HOSTS` | `frozenset[str]` | `{"prod", "production", "staging"}` and `{"localhost", "127.0.0.1", "0.0.0.0", "::1"}`. |
| `_Base(BaseSettings)` | `SettingsConfigDict(env_file=".env", extra="ignore", populate_by_name=True)` | Base settings class accepting both uppercase env aliases and snake_case field names. |
| `_is_local_url(url: str) -> bool` | Helper | Detects whether a URL hostname points to localhost/loopback. |
| `LLMProviderEnum(StrEnum)` | `FAKE`, `OPENAI`, `OPENROUTER`, `GEMINI`, `COHERE`, `VERCEL` | Enum of valid provider identifiers used by `llm_provider`, `embed_provider`, and `rerank_provider`. |
| `AppSettings(_Base)` | Pydantic Settings model | Holds all configuration groups: deployment profile (`app_env`), LLM (`llm_*`), embeddings (`embed_provider`, `embed_cache_*`), reranker (`rerank_*`), provider credentials/endpoints (OpenAI, OpenRouter, Gemini, Vercel, Cohere), Qdrant (`qdrant_*`, `use_hybrid_search`, `hybrid_fetch_k`), Pinecone (`pinecone_*`), ingestion (`ingest_*`), semantic cache (`cache_*`, `redis_url`), metadata filter (`metadata_filter_fields`), query summarizer (`query_summarizer_enabled`, `summarizer_*`), and GitHub MCP (`github_*`, `mcp_public_mode`). |
| `AppSettings.github_owner_allowlist_entries` | `@property -> tuple[str, ...]` | Parses comma-separated `GITHUB_OWNER_ALLOWLIST`. |
| `AppSettings.github_repo_allowlist_entries` | `@property -> tuple[str, ...] \| None` | Parses comma-separated `GITHUB_REPO_ALLOWLIST` (`None` if empty). |
| `AppSettings.allowed_metadata_filter_fields` | `@property -> frozenset[str]` | Parses comma-separated `METADATA_FILTER_FIELDS`. |
| `AppSettings.model_dump(**kwargs)` | `expose_secrets: bool = False` | Masks all `SecretStr` fields with `***REDACTED***` unless `expose_secrets=True` is explicitly passed. |
| `AppSettings.redacted_dict() -> dict[str, Any]` | Alias for `model_dump()` | Returns a log-safe dictionary of settings. |
| `AppSettings._check_production_service_urls()` | `@model_validator(mode="after")` | Raises `ConfigError` if `APP_ENV` is `prod`/`production`/`staging` while `QDRANT_URL` or `REDIS_URL` still points to localhost. |
| `get_settings() -> AppSettings` | Module-cached factory | Checks `.env` `st_mtime` on every call and rebuilds `AppSettings` automatically when `.env` changes on disk. |
| `reset_settings_cache() -> None` | Cache resetter | Clears `_settings_cache` and `_settings_env_mtime` (used by tests and `reset_llm_cache()`). |

## Connections & Data Flow
- **Upstream callers:** Almost every module in the repository (`core/dependency/providers.py`, all `domains/infrastructure/*/factory.py` and adapters, `evaluation/bootstrap.py`, `deep_evals_matric/bootstrap.py`, `scripts/*`, `tests/*`).
- **Downstream calls:** `project6_1.core.exceptions.base.ConfigError`, `pydantic`, `pydantic_settings`.
- **Important coupling:** `tests/unit/test_provider_failures.py::test_llm_registry_covers_every_enum_value` asserts that every member of `LLMProviderEnum` is registered in `domains/infrastructure/llm/factory.py::LLM_REGISTRY`.

## How to Run
```bash
# Verify settings parsing, env overrides, and production URL guard
uv run pytest tests/unit/test_provider_failures.py tests/unit/test_query_summarizer.py -k "settings or production or dev_env" -v

# Inspect redacted active settings from .env
uv run python -c "import json; from project6_1.core.config.settings import get_settings; print(json.dumps(get_settings().redacted_dict(), indent=2, default=str))"
```
