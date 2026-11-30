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
