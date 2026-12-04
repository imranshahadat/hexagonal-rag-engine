---
name: llm-fabric-errors
description: >-
  Lightweight top-level router for the `llm_fabric_errors` (`project6_1`)
  hexagonal LLM & RAG repository. Activate for broad architectural orientation
  or to pick the exact focused subsystem skill without loading unnecessary
  context.
---

# `llm_fabric_errors` (`project6_1`) — Master Skill Router

> **Context-Window Rule (Progressive Disclosure):** Do **not** scan the entire repo or load every architecture doc. Load **only** the specialized skill below that matches the current task.

## Specialized Workspace Skills (`.agents/skills/`)

| Task / Area | Skill Name | Skill Path | What It Covers |
| :--- | :--- | :--- | :--- |
| Adding/modifying Chat LLMs, Embeddings, Rerankers, Summarizer, Retries, Exceptions | `llm-providers` | [`.agents/skills/llm-providers/SKILL.md`](./.agents/skills/llm-providers/SKILL.md) | `core/config/settings.py`, `core/exceptions/llm.py`, `core/resilience/retry.py`, `domains/infrastructure/{llm,embed,reranker,shared}/`, Anthropic checklist |
| Adding/modifying Upload Staging, Loaders (PDF/OCR, DOCX, CSV/JSON/HTML), Splitter, Indexing/Rollback | `rag-ingestion` | [`.agents/skills/rag-ingestion/SKILL.md`](./.agents/skills/rag-ingestion/SKILL.md) | `domains/infrastructure/ingestion/`, SSRF/magic-byte guards, `RecursiveSplitter`, `IngestionService`, `scripts/upload.py` |
| Modifying Qdrant Vector Store, Hybrid RRF Search, Metadata Filters, or Redis Semantic Cache | `vector-store-cache` | [`.agents/skills/vector-store-cache/SKILL.md`](./.agents/skills/vector-store-cache/SKILL.md) | `domains/infrastructure/{vector_store,cache}/`, `_source_lower` case-insensitive filtering, RediSearch KNN + bounded SCAN + eviction locks |
| Running or extending DeepEval + GEval Evals, Judges, Deterministic/LLM Metrics, 429/503 Resilience | `rag-evals` | [`.agents/skills/rag-evals/SKILL.md`](./.agents/skills/rag-evals/SKILL.md) | `deep_evals_matric/`, `deep_evals_matric/evaluation/`, `src/project6_1/evaluation/`, `golden_dataset/`, `results/` |
| Modifying GitHub MCP Q&A Agent, Allowlists, Rug-Pull Checks, Prompt/Output Scanners, Secret Redaction | `mcp-github-agent` | [`.agents/skills/mcp-github-agent/SKILL.md`](./.agents/skills/mcp-github-agent/SKILL.md) | `domains/infrastructure/mcp_github/`, `core/security/guard.py`, `scripts/github_chat.py`, 6-stage defense-in-depth pipeline |
| Writing Tests, Debugging Fixtures/Isolation, Running Ruff / Pyright Strict / Smoke Checks | `testing-quality-gates` | [`.agents/skills/testing-quality-gates/SKILL.md`](./.agents/skills/testing-quality-gates/SKILL.md) | `tests/`, `pyrightconfig.json`, `pyproject.toml`, `Makefile`, `scripts/verify_all.py`, known broken scripts |

## Deep Reference Docs (Read Only If Needed)

- Full system map & verified latent issues: [`ARCHITECTURE.md`](./ARCHITECTURE.md)
- Step-by-step extension blueprints (worked Anthropic example): [`INTEGRATION_GUIDE.md`](./INTEGRATION_GUIDE.md)
- Modular evals architecture & extension guide: [`deep_evals_matric/EVALS_ARCHITECTURE_GUIDE.md`](./deep_evals_matric/EVALS_ARCHITECTURE_GUIDE.md)
- Per-folder symbol tables: `<any-folder>/ARCHITECTURE.md`

## Universal Repo Invariants

1. **Hexagonal boundary:** `src/project6_1/domains/interfaces/` is pure Python (zero imports from `core/`, `infrastructure/`, or third-party SDKs).
2. **Strict static analysis:** Python 3.12+, `from __future__ import annotations`, Pyright `strict` (`src` + `tests`), Ruff `line-length=100`.
3. **Hard test gate:** `LLMProviderEnum` MUST match `LLM_REGISTRY` 1:1 (`test_llm_registry_covers_every_enum_value`).
4. **Secret hygiene:** All credentials use `SecretStr | None`; never commit real keys to `example.env`.
5. **Real entry point:** Use `uv run python -m project6_1` (not `make run`, whose default `ENTRY=src/app/main.py` does not exist).
6. **Quality gate command:** `make check` (`uv run ruff check` + `ruff format --check` + `uv run pyright` + `uv run pytest tests/ -v`).
