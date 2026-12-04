# `src/project6_1/core/` — Core Cross-Cutting Layer

## Purpose
Owns all application-wide, domain-agnostic infrastructure concerns: environment configuration, dependency-injection/singleton wiring, typed exception hierarchies, secret-redacting structured logging, transient-error retry policies, and prompt/output security guards.

## Subdirectories

| Directory | Responsibility | Documentation |
| :--- | :--- | :--- |
| `config/` | Pydantic `AppSettings`, `LLMProviderEnum`, `.env` mtime-aware caching, production URL guards, secret-masking `model_dump()`. | [`config/ARCHITECTURE.md`](./config/ARCHITECTURE.md) |
| `dependency/` | Cached singleton getters (`get_llm`, `get_semantic_cache`, `get_query_summarizer`), provider defaults, and `run_startup_health_checks()`. | [`dependency/ARCHITECTURE.md`](./dependency/ARCHITECTURE.md) |
| `exceptions/` | Application exception hierarchy (`AppError`, `ConfigError`, `LLMError` with auto-matching, `IngestionError`, `VectorStoreError`, `Mcp*Error`). | [`exceptions/ARCHITECTURE.md`](./exceptions/ARCHITECTURE.md) |
| `logging/` | `structlog` JSON/console configuration and `redact_sensitive` processor. | [`logging/ARCHITECTURE.md`](./logging/ARCHITECTURE.md) |
| `resilience/` | Async Tenacity retry helper (`with_retry`) with random exponential backoff for transient LLM errors. | [`resilience/ARCHITECTURE.md`](./resilience/ARCHITECTURE.md) |
| `security/` | Dependency-free text guards (`redact_secrets`, `scan_injection`, `sanitize_chunks`, `UNTRUSTED_*` prompt delimiters). | [`security/ARCHITECTURE.md`](./security/ARCHITECTURE.md) |

## Connections & Data Flow
- **Upstream callers:** Every module in `domains/infrastructure/`, `evaluation/`, `scripts/`, `deep_evals_matric/`, and `tests/`.
- **Downstream calls:**
  - `config/`, `exceptions/`, `logging/`, `resilience/`, and `security/` depend only on stdlib / third-party libraries and each other (never on `domains/`).
  - `dependency/providers.py` is the composition root that bridges `core/config/` to `domains/infrastructure/` factories (`llm`, `embed`, `cache`) and `qdrant_client`.

## How to Run
```bash
# Run unit tests covering all core modules
uv run pytest tests/unit/test_exceptions.py tests/unit/test_retry.py tests/unit/test_guard.py tests/unit/test_provider_failures.py -v

# Strict type check core/
uv run pyright src/project6_1/core
```
