# `src/project6_1/domains/` — Hexagonal Domain Layer

## Purpose
Implements the repository's **Hexagonal Architecture (Ports & Adapters)** boundary by strictly separating provider-agnostic abstract contracts (`interfaces/`) from concrete third-party service implementations (`infrastructure/`).

## Subdirectories

| Directory | Responsibility | Documentation |
| :--- | :--- | :--- |
| `interfaces/` | Abstract base classes (Ports), `TypedDict` payloads, and shared domain validation rules (8 ports: `llm`, `embed`, `vector_store`, `reranker`, `ingestion`, `semantic_cache`, `metadata_filter`, `query_summarizer`). | [`interfaces/ARCHITECTURE.md`](./interfaces/ARCHITECTURE.md) |
| `infrastructure/` | Concrete vendor adapters, registry factories, builders, orchestration services, and the GitHub MCP agent implementing the ports in `interfaces/`. | [`infrastructure/ARCHITECTURE.md`](./infrastructure/ARCHITECTURE.md) |

## Connections & Data Flow
- **Dependency rule:** `infrastructure/` depends on `interfaces/` and `core/`. `interfaces/` depends ONLY on Python stdlib (zero imports from `core/` or `infrastructure/`).
- **Upstream callers:** `core/dependency/providers.py`, `evaluation/agent.py`, `evaluation/bootstrap.py`, `scripts/*`, `deep_evals_matric/bootstrap.py`, and `tests/*`.
- **Downstream targets:** External LLM/embedding/reranker APIs, Qdrant, Redis, local filesystem / HTTPS downloads, and GitHub's MCP server.

## How to Run
```bash
# Run all unit and integration tests covering domain ports and adapters
uv run pytest tests/unit tests/integration -v

# Strict type check the entire domains package
uv run pyright src/project6_1/domains
```
