# `tests/` — Automated Test Suite

## Purpose
Contains the repository's `pytest` suite (`asyncio_mode = "auto"` configured in `pyproject.toml`), organized into hermetic unit tests (`unit/`), offline end-to-end ingestion/search integration tests (`integration/`), and real-pipeline DeepEval tests (`deepeval/`, currently commented out). Ensures developers' local `.env` files never pollute automated tests.

## Subdirectories

| Directory | Scope | Documentation |
| :--- | :--- | :--- |
| `unit/` | Hermetic unit tests for adapters, factories, retries, guards, filters, splitter, ingestion staging, semantic cache, query summarizer, reranker, and MCP agent. | [`unit/ARCHITECTURE.md`](./unit/ARCHITECTURE.md) |
| `integration/` | End-to-end Upload → Load → Split → Embed → Upsert → Search + batch rollback tests using lightweight fakes. | [`integration/ARCHITECTURE.md`](./integration/ARCHITECTURE.md) |
| `deepeval/` | Real-pipeline DeepEval quality & RAG test suite (currently commented out in all 3 files). | [`deepeval/ARCHITECTURE.md`](./deepeval/ARCHITECTURE.md) |

## File-by-File Breakdown

| File | Key Symbols | Inputs / Outputs | Role |
| :--- | :--- | :--- | :--- |
| `__init__.py` | Package marker comment | — | Enables `tests.*` package imports under pytest. |
| `conftest.py` | Sets `AppSettings.model_config["env_file"] = None` at import time | Applies to all test packages (`unit/`, `integration/`, etc.) | Prevents developer `.env` files from leaking into tests; tests build `AppSettings` from explicit kwargs or `monkeypatch.setenv`. |
| `test_mcp_agent.py` | Duplicate of `tests/unit/test_mcp_agent.py` (13 async tests + `FakeGeminiModel`, `FakeMcpClient`, `FakeSession`) | Runs offline against `GitHubQAAgent` | **Duplicate test file** — pytest collects and runs these same 13 tests both here and in `tests/unit/test_mcp_agent.py`. |

## Connections & Data Flow
- **Upstream callers:** `make test`, `make check`, `docker compose run --rm tests`, and direct `uv run pytest` invocations.
- **Downstream calls:** `src/project6_1/*` (`core/*`, `domains/*`), `fakeredis`, `pytest`, `pytest-asyncio`, `qdrant_client.models`, `google.genai.types`.

## How to Run
```bash
# Run the full test suite (verbose)
make test
uv run pytest tests/ -v

# Run tests with coverage
uv run pytest tests/ --cov=project6_1

# Run tests inside Docker Compose
docker compose run --rm tests
```
