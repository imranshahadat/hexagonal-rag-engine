# `src/project6_1/` — Application Package Root

## Purpose
Main installable Python package (`project6-1` in `pyproject.toml`). Implements a **Hexagonal (Ports & Adapters)** LLM & RAG platform with strict separation between cross-cutting primitives (`core/`), abstract domain contracts (`domains/interfaces/`), concrete external-service adapters (`domains/infrastructure/`), and the production RAG evaluation agent (`evaluation/`).

## File-by-File Breakdown

| File | Classes / Functions | Inputs / Outputs | Role |
| :--- | :--- | :--- | :--- |
| `__init__.py` | `main() -> None` | Reads `.env` via `get_settings()`; prints sorted `component: status` lines to stdout. | Package entry point bound to `project6-1` console script in `pyproject.toml`. Uses lazy imports inside `main()` to keep `import project6_1` fast and cycle-free. Calls `configure_logging(json_renderer=False)` and `asyncio.run(run_startup_health_checks())`. |
| `__main__.py` | Module script calling `main()` | CLI invocation (`python -m project6_1`). | Enables executing the package as a module for startup health checks and Docker `CMD ["python", "-m", "project6_1"]`. |

## Subdirectories

| Directory | Responsibility | Documentation |
| :--- | :--- | :--- |
| `core/` | Cross-cutting foundation: settings, DI providers, exception hierarchy, redacted structlog, Tenacity retry, prompt-injection & secret guards. | [`core/ARCHITECTURE.md`](./core/ARCHITECTURE.md) |
| `domains/` | Hexagonal domain layer split into abstract ports (`interfaces/`) and concrete adapters (`infrastructure/`). | [`domains/ARCHITECTURE.md`](./domains/ARCHITECTURE.md) |
| `evaluation/` | Real production `PipelineRagAgent` and `build_pipeline_agent()` factory shared by `deep_evals_matric/` and `tests/deepeval/`. | [`evaluation/ARCHITECTURE.md`](./evaluation/ARCHITECTURE.md) |

## Connections & Data Flow
- **Upstream callers:**
  - `pyproject.toml` console script `project6-1 = "project6_1:main"`.
  - `Dockerfile` default command `CMD ["python", "-m", "project6_1"]`.
  - CLI applications in `scripts/` (`chat.py`, `upload.py`, `github_chat.py`, `verify_all.py`, etc.).
  - Evaluation harness in `deep_evals_matric/` (imports `project6_1.evaluation.agent`, `project6_1.core.config.settings`, and infrastructure factories).
  - Test suites in `tests/`.
- **Downstream calls (from `__init__.py`):**
  - `project6_1.core.logging.setup.configure_logging`
  - `project6_1.core.dependency.providers.run_startup_health_checks` (which exercises `llm`, `embed`, `qdrant_client`, and `semantic_cache`).

## How to Run
```bash
# Run startup health checks (LLM, embed, Qdrant, Redis)
uv run python -m project6_1

# Equivalent via installed console script
uv run project6-1

# Type check & lint this package
uv run pyright src/project6_1
uv run ruff check src/project6_1
```
