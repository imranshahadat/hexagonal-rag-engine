---
name: testing-quality-gates
description: >-
  Use when writing tests, debugging pytest fixtures/isolation, fixing Pyright
  strict or Ruff lint errors, or running offline/live verification scripts and
  Docker test suites in `llm_fabric_errors`.
---

# Skill: Testing, Isolation & Quality Gates (`llm_fabric_errors`)

## Exact Files Owned by This Workflow

- **Pytest Config & Fixtures:** `pyproject.toml` (`[tool.pytest.ini_options]`, `asyncio_mode="auto"`, `filterwarnings=["error::DeprecationWarning:project6_1.*"]`), `tests/conftest.py`, `tests/unit/conftest.py`
- **Static Analysis Config:** `pyrightconfig.json` (`strict`, `src` + `tests`, `reportUnusedImport="error"`, `reportUnusedVariable="error"`), `pyproject.toml` (`[tool.ruff]`, `line-length=100`, `select=["E","F","W","I","B","UP","C4","SIM","RUF","ASYNC","S"]`, ignores `S101`, `E501`)
- **Automation & Containers:** `Makefile`, `Dockerfile`, `docker-compose.yml`
- **Smoke Scripts:** `scripts/verify_all.py` (offline + `--live`), `scripts/verify_gemini.py`, `scripts/verify_reranker.py`, `scripts/av.py`, `scripts/check_vercel_embed.py`

## Test Isolation Rules (Critical)

1. **`tests/conftest.py`** sets `AppSettings.model_config["env_file"] = None` globally so local `.env` files never leak into automated tests. Always construct `AppSettings(...)` with explicit kwargs or `monkeypatch.setenv(...)`.
2. **`tests/unit/conftest.py`** runs an `autouse=True` fixture (`_isolate_config_env`) stripping 38 app-config env vars (while intentionally leaving API keys untouched).
3. **Never make network calls in `tests/unit/` or `tests/integration/`:**
   - Stub LangChain/vendor SDKs via `sys.modules` (see `tests/unit/test_embedding.py` and `tests/unit/test_gemini_embed.py`).
   - Use `fakeredis.aioredis.FakeRedis()` for `RedisSemanticCache` (see `tests/unit/test_semantic_cache.py`).
   - Inject fake `BaseEmbed` / `BaseVectorStore` / `BaseLLM` / `McpClient` / `GeminiModel` doubles.
4. **Hard parity gate:** `tests/unit/test_provider_failures.py::test_llm_registry_covers_every_enum_value` fails immediately if `LLMProviderEnum` and `LLM_REGISTRY` diverge.

## Known Test & Script Gotchas

- `Makefile#L15` sets `ENTRY ?= src/app/main.py` (non-existent); do **not** run `make run` without overriding `ENTRY`. Use `uv run python -m project6_1`.
- `tests/test_mcp_agent.py` duplicates `tests/unit/test_mcp_agent.py` (both get collected by `pytest tests/`).
- `tests/unit/test_qdrant_store.py` is empty; `tests/deepeval/*` is completely commented out (collects 0 tests).
- `tests/unit/verify_embedding.py#L8` has a wrong `_SRC` path (`tests/unit/src`).
- `scripts/check_vercel_embed.py#L67` fails under default `EMBED_CACHE_ENABLED=true` because `build_embed()` returns `CachedEmbed`.

## Standard Verification Sequence (Run After Every Code Change)

```bash
uv run ruff check src tests
uv run ruff format --check .
uv run pyright
uv run pytest tests/ -v
uv run python scripts/verify_all.py          # offline end-to-end smoke test
```
