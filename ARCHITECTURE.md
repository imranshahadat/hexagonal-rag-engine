# `llm_fabric_errors` — System Architecture Overview

## Purpose
`llm_fabric_errors` (package name `project6-1` / import name `project6_1`) is a Python 3.12 **Hexagonal Architecture (Ports & Adapters)** LLM & RAG platform. It provides:
1. **Multi-provider LLM, Embedding, and Reranker adapters** selected via `.env` registries (`fake`, `openai`, `openrouter`, `gemini`, `cohere`, `vercel`) with unified exception mapping and Tenacity retries.
2. **Secure RAG Ingestion Pipeline**: SSRF-hardened & magic-byte-verified upload staging → PDF/DOCX/TXT/MD/CSV/TSV/JSON/HTML loaders (with optional Tesseract OCR) → table-aware recursive splitting → batched embedding & Qdrant indexing with transactional rollback.
3. **Production Retrieval & Generation Path**: optional LLM query summarization → LRU-cached embeddings → Redis semantic caching (RediSearch HNSW KNN + bounded SCAN fallback) → Qdrant dense/RRF-hybrid search with allowlisted case-insensitive metadata filtering → optional Cohere reranking → prompt-injection chunk sanitization & secret redaction → grounded LLM answer.
4. **Real-Pipeline DeepEval + GEval Evaluation Harness (`deep_evals_matric/`)**: stage-modular evaluation (`retrieval`, `generator`, `security`, `latency`) with 429/503 exponential backoff, `Retry-After` honoring, RPM pacing, circuit breaker, and atomic `results/history.json` tracking.
5. **Defense-in-Depth GitHub MCP Q&A Agent (`domains/infrastructure/mcp_github/`)**: read-only Gemini function-calling agent over GitHub's Streamable HTTP MCP server with allowlisting, SHA-256 rug-pull verification, owner/repo argument pinning, token budgets, and audit trails.

---

## Root Files Breakdown

| File | Role & Key Details |
| :--- | :--- |
| `pyproject.toml` | Package definition (`project6-1`, `uv_build`, `requires-python >= 3.12`), console script `project6-1 = "project6_1:main"`, optional provider extras (`openai`, `anthropic`, `gemini`, `openrouter`, `vercel`, `cohere`, `qdrant`, `all`), Ruff (`line-length=100`, `target-version="py312"`), Pyright (`strict`), pytest (`asyncio_mode="auto"`, `testpaths=["tests"]`), and dev deps (`pytest`, `pytest-asyncio`, `pytest-cov`, `ruff`, `pyright`, `fakeredis`). |
| `Makefile` | Developer workflow automation: `make setup`, `make run`, `make format`, `make lint`, `make pyright`, `make test`, `make check`, `make verify`, `make vscode-settings`, `make vscode`, `make add PKG=...`. **Known discrepancy:** `ENTRY ?= src/app/main.py` points to a non-existent file; use `uv run python -m project6_1` or `make run ENTRY=scripts/chat.py`. |
| `pyrightconfig.json` | Strict-mode Pyright config covering `src` and `tests` (`reportMissingTypeStubs: "none"`, `reportUnusedImport: "error"`, `reportUnusedVariable: "error"`). |
| `example.env` | Placeholder environment template mirroring `AppSettings` aliases. **Known discrepancy:** lines 1–122 and lines 124–260 duplicate the entire config block (with the GitHub MCP block only appearing in the second copy at lines 237–251). |
| `Dockerfile` | Two-stage `python:3.12-slim` image: installs `uv`, runs `uv sync --frozen --no-dev --all-extras`, installs `tesseract-ocr` for scanned PDF OCR, and defaults to `CMD ["python", "-m", "project6_1"]`. |
| `docker-compose.yml` | Local/staging stack defining `qdrant` (`qdrant/qdrant`), `redis` (`redis/redis-stack-server` with RediSearch + healthcheck), `app` (mounts `./uploads:/app/uploads`), and profile `tests` (`python -m pytest tests -q`). |
| `README.md` | High-level feature summary, tech stack, quick start, Docker usage, and `APP_ENV` profile explanation. |
| `FIXES.md` | Historical log of 30 P0–P2 architecture, security, caching, rollback, and typing fixes verified against the test suite. |
| `INTEGRATION_GUIDE.md` | Concrete extension blueprints for adding providers/adapters, including a complete worked Anthropic / Claude guide. |
| `SKILL.md` | Self-contained AI coding agent reference (also mirrored at `.agents/skills/llm-fabric-errors/SKILL.md`). |
| `.python-version`, `.gitignore`, `uv.lock`, `LICENSE` | Pins Python 3.12, git ignore rules, locked `uv` dependency graph, Apache 2.0 license. |

---

## Complete Directory Architecture Map

| Directory | Responsibility | Documentation |
| :--- | :--- | :--- |
| `src/` | `src`-layout package root (`uv_build`) | [`src/ARCHITECTURE.md`](./src/ARCHITECTURE.md) |
| `src/project6_1/` | Application package root & `main()` health-check CLI | [`src/project6_1/ARCHITECTURE.md`](./src/project6_1/ARCHITECTURE.md) |
| `src/project6_1/core/` | Cross-cutting primitives (config, DI, exceptions, logging, retry, security) | [`src/project6_1/core/ARCHITECTURE.md`](./src/project6_1/core/ARCHITECTURE.md) |
| `src/project6_1/core/config/` | `AppSettings`, `LLMProviderEnum`, `.env` mtime cache, prod URL validator | [`src/project6_1/core/config/ARCHITECTURE.md`](./src/project6_1/core/config/ARCHITECTURE.md) |
| `src/project6_1/core/dependency/` | Cached singletons (`get_llm`, `get_semantic_cache`, `get_query_summarizer`) & health checks | [`src/project6_1/core/dependency/ARCHITECTURE.md`](./src/project6_1/core/dependency/ARCHITECTURE.md) |
| `src/project6_1/core/exceptions/` | `AppError` hierarchy & `LLMError.from_provider_error()` auto-matcher | [`src/project6_1/core/exceptions/ARCHITECTURE.md`](./src/project6_1/core/exceptions/ARCHITECTURE.md) |
| `src/project6_1/core/logging/` | `structlog` JSON/console setup & `redact_sensitive` processor | [`src/project6_1/core/logging/ARCHITECTURE.md`](./src/project6_1/core/logging/ARCHITECTURE.md) |
| `src/project6_1/core/resilience/` | Tenacity `with_retry()` async exponential backoff for transient LLM errors | [`src/project6_1/core/resilience/ARCHITECTURE.md`](./src/project6_1/core/resilience/ARCHITECTURE.md) |
| `src/project6_1/core/security/` | `redact_secrets`, `scan_injection`, `sanitize_chunks`, `UNTRUSTED_*` | [`src/project6_1/core/security/ARCHITECTURE.md`](./src/project6_1/core/security/ARCHITECTURE.md) |
| `src/project6_1/domains/` | Hexagonal domain boundary (`interfaces/` vs `infrastructure/`) | [`src/project6_1/domains/ARCHITECTURE.md`](./src/project6_1/domains/ARCHITECTURE.md) |
| `src/project6_1/domains/interfaces/` | All 8 pure-Python domain Ports (zero external dependencies) | [`src/project6_1/domains/interfaces/ARCHITECTURE.md`](./src/project6_1/domains/interfaces/ARCHITECTURE.md) |
| `src/project6_1/domains/interfaces/llm/` | `BaseLLM`, `Message` | [`src/project6_1/domains/interfaces/llm/ARCHITECTURE.md`](./src/project6_1/domains/interfaces/llm/ARCHITECTURE.md) |
| `src/project6_1/domains/interfaces/embed/` | `BaseEmbed`, `EmbedRequest` | [`src/project6_1/domains/interfaces/embed/ARCHITECTURE.md`](./src/project6_1/domains/interfaces/embed/ARCHITECTURE.md) |
| `src/project6_1/domains/interfaces/vector_store/` | `BaseVectorStore`, `VectorDocument`, `SearchQuery`, `SearchResult` | [`src/project6_1/domains/interfaces/vector_store/ARCHITECTURE.md`](./src/project6_1/domains/interfaces/vector_store/ARCHITECTURE.md) |
| `src/project6_1/domains/interfaces/reranker/` | `BaseReranker`, `RerankRequest`, `RerankResult` | [`src/project6_1/domains/interfaces/reranker/ARCHITECTURE.md`](./src/project6_1/domains/interfaces/reranker/ARCHITECTURE.md) |
| `src/project6_1/domains/interfaces/ingestion/` | `BaseLoader`, `BaseSplitter`, `SourceFile`, `Document`, `Chunk`, `IngestionResult` | [`src/project6_1/domains/interfaces/ingestion/ARCHITECTURE.md`](./src/project6_1/domains/interfaces/ingestion/ARCHITECTURE.md) |
| `src/project6_1/domains/interfaces/semantic_cache/` | `BaseSemanticCache`, `CacheHit`, `CacheEntry` | [`src/project6_1/domains/interfaces/semantic_cache/ARCHITECTURE.md`](./src/project6_1/domains/interfaces/semantic_cache/ARCHITECTURE.md) |
| `src/project6_1/domains/interfaces/metadata_filter/` | `BaseMetadataFilterBuilder`, `MetadataFilterError`, `parse_filter_conditions` | [`src/project6_1/domains/interfaces/metadata_filter/ARCHITECTURE.md`](./src/project6_1/domains/interfaces/metadata_filter/ARCHITECTURE.md) |
| `src/project6_1/domains/interfaces/query_summarizer/` | `BaseQuerySummarizer`, `SummarizedQuery` | [`src/project6_1/domains/interfaces/query_summarizer/ARCHITECTURE.md`](./src/project6_1/domains/interfaces/query_summarizer/ARCHITECTURE.md) |
| `src/project6_1/domains/infrastructure/` | Concrete vendor adapters, factories, and services | [`src/project6_1/domains/infrastructure/ARCHITECTURE.md`](./src/project6_1/domains/infrastructure/ARCHITECTURE.md) |
| `src/project6_1/domains/infrastructure/llm/` | 6 chat adapters, `BaseLangChainLLM`, `LLM_REGISTRY`, `LLMQuerySummarizer` | [`src/project6_1/domains/infrastructure/llm/ARCHITECTURE.md`](./src/project6_1/domains/infrastructure/llm/ARCHITECTURE.md) |
| `src/project6_1/domains/infrastructure/embed/` | 4 embed adapters, `BaseLangChainEmbed`, `EMBED_REGISTRY`, `CachedEmbed` | [`src/project6_1/domains/infrastructure/embed/ARCHITECTURE.md`](./src/project6_1/domains/infrastructure/embed/ARCHITECTURE.md) |
| `src/project6_1/domains/infrastructure/vector_store/` | `QdrantVectorStore`, `QdrantFilterBuilder`, `VECTOR_STORE_REGISTRY` | [`src/project6_1/domains/infrastructure/vector_store/ARCHITECTURE.md`](./src/project6_1/domains/infrastructure/vector_store/ARCHITECTURE.md) |
| `src/project6_1/domains/infrastructure/reranker/` | `CohereReranker`, `BaseLangChainReranker`, `RERANKER_REGISTRY` | [`src/project6_1/domains/infrastructure/reranker/ARCHITECTURE.md`](./src/project6_1/domains/infrastructure/reranker/ARCHITECTURE.md) |
| `src/project6_1/domains/infrastructure/cache/` | `RedisSemanticCache` (RediSearch KNN + bounded SCAN), `CACHE_REGISTRY` | [`src/project6_1/domains/infrastructure/cache/ARCHITECTURE.md`](./src/project6_1/domains/infrastructure/cache/ARCHITECTURE.md) |
| `src/project6_1/domains/infrastructure/ingestion/` | `stage_upload`, 6 loaders, `RecursiveSplitter`, `IngestionService` | [`src/project6_1/domains/infrastructure/ingestion/ARCHITECTURE.md`](./src/project6_1/domains/infrastructure/ingestion/ARCHITECTURE.md) |
| `src/project6_1/domains/infrastructure/mcp_github/` | `GitHubQAAgent`, `GitHubMcpClient`, `scanner.py` | [`src/project6_1/domains/infrastructure/mcp_github/ARCHITECTURE.md`](./src/project6_1/domains/infrastructure/mcp_github/ARCHITECTURE.md) |
| `src/project6_1/domains/infrastructure/shared/` | `convert_message_to_langchain`, `extract_text_from_content` | [`src/project6_1/domains/infrastructure/shared/ARCHITECTURE.md`](./src/project6_1/domains/infrastructure/shared/ARCHITECTURE.md) |
| `src/project6_1/evaluation/` | Real production `PipelineRagAgent` & `build_pipeline_agent()` | [`src/project6_1/evaluation/ARCHITECTURE.md`](./src/project6_1/evaluation/ARCHITECTURE.md) |
| `deep_evals_matric/` | Standalone DeepEval + GEval evaluation harness & CLI | [`deep_evals_matric/ARCHITECTURE.md`](./deep_evals_matric/ARCHITECTURE.md) |
| `deep_evals_matric/evaluation/` | Modular evaluation stages (`retrieval`, `generator`, `security`, `latency`) & judge resilience | [`deep_evals_matric/evaluation/ARCHITECTURE.md`](./deep_evals_matric/evaluation/ARCHITECTURE.md) |
| `scripts/` | Terminal CLIs (`chat.py`, `upload.py`, `github_chat.py`) & smoke tests | [`scripts/ARCHITECTURE.md`](./scripts/ARCHITECTURE.md) |
| `tests/` | Pytest suite root & `.env`-disabling `conftest.py` | [`tests/ARCHITECTURE.md`](./tests/ARCHITECTURE.md) |
| `tests/unit/` | Hermetic unit tests for all adapters, guards, factories, and utilities | [`tests/unit/ARCHITECTURE.md`](./tests/unit/ARCHITECTURE.md) |
| `tests/integration/` | End-to-end offline Upload → Index → Search + rollback tests | [`tests/integration/ARCHITECTURE.md`](./tests/integration/ARCHITECTURE.md) |
| `tests/deepeval/` | Real-pipeline pytest DeepEval suite (currently commented out) | [`tests/deepeval/ARCHITECTURE.md`](./tests/deepeval/ARCHITECTURE.md) |
| `golden_dataset/` | Golden retriever & generator evaluation JSON datasets | [`golden_dataset/ARCHITECTURE.md`](./golden_dataset/ARCHITECTURE.md) |
| `mydoc/` | Raw source PDFs for RAG ingestion & golden evaluation | [`mydoc/ARCHITECTURE.md`](./mydoc/ARCHITECTURE.md) |
| `results/` | Timestamped evaluation run outputs & cumulative `history.json` | [`results/ARCHITECTURE.md`](./results/ARCHITECTURE.md) |
| `uploads/` | Staged upload directory (`INGEST_UPLOAD_DIR`) | [`uploads/ARCHITECTURE.md`](./uploads/ARCHITECTURE.md) |
| `profile/` | Developer portfolio JSON template (`profile.json.example`) | [`profile/ARCHITECTURE.md`](./profile/ARCHITECTURE.md) |
| `usefulscript/` | Copy-paste upload CLI command reference | [`usefulscript/ARCHITECTURE.md`](./usefulscript/ARCHITECTURE.md) |
| `.vscode/` | Strict-mode VS Code Python/Pyright/Ruff workspace settings | [`.vscode/ARCHITECTURE.md`](./.vscode/ARCHITECTURE.md) |

---

## End-to-End Data Flows

### 1. Document Ingestion Flow (`IngestionService.ingest_and_index` / `scripts/upload.py`)
```text
File / Dir / Bytes / HTTPS URL
  └─► upload.stage_upload()          [sanitize_filename, size check, magic bytes, SSRF guard -> uploads/]
        └─► factory.build_loader()   [PdfLoader (+Tesseract OCR) | DocxLoader | Text/Json/Csv/HtmlLoader]
              └─► RecursiveSplitter  [text hierarchy + header-repeating markdown table split -> Chunks]
                    └─► point_id_from(chunk["id"]) -> UUID
                          └─► build_embed() (CachedEmbed -> BaseLangChainEmbed + with_retry -> float32)
                                └─► QdrantVectorStore.upsert() [wait=True, _source_lower, batch=100]
                                      └─► On batch error in IngestionService: _rollback_index() -> delete() -> IndexingError
```

### 2. Interactive RAG Query Flow (`scripts/chat.py::RagChat.ask`)
```text
User Question
  └─► [Optional] LLMQuerySummarizer.summarize()   (if QUERY_SUMMARIZER_ENABLED & words >= min)
        └─► CachedEmbed -> BaseLangChainEmbed.generate_embedding()
              └─► [Optional] RedisSemanticCache.lookup(scope="chat-cli")
                    ├─ HIT (>= 0.92 cosine): redact_secrets() -> Return cached answer
                    └─ MISS:
                          └─► QdrantVectorStore.search(top_k=20, filter=QdrantFilterBuilder.build(...))
                                └─► [Optional] CohereReranker.rerank(top_k=4)
                                      └─► core/security/guard.sanitize_chunks() + <untrusted_context>
                                            └─► BaseLangChainLLM.generate() [asyncio.to_thread + with_retry]
                                                  └─► RedisSemanticCache.store() -> redact_secrets() -> Answer + Sources
```

### 3. Evaluation Harness Flow (`deep_evals_matric`)
```text
golden_dataset/*.json ──► types.load_dataset()
                              │
bootstrap.build_default_agent() -> PipelineRagAgent (real CachedEmbed + Qdrant + Chat LLM; rejects fake)
judge.create_judge()            -> DeepEval OpenAIModel (Vercel / Cent / OpenRouter)
                              │
                              ▼
pipeline.run_evaluation() -> Evaluator.run_batch(Semaphore)
   ├─ RetrievalStage  (retrieval_keyword [offline] + contextual_relevancy [judge])
   ├─ GeneratorStage  (answer_relevancy + faithfulness + correctness GEval [judge])
   ├─ SecurityStage   (security_pii_leakage + security_prompt_injection GEval [judge])
   └─ LatencyStage    (latency_ms <= 10000 [offline])
         ▲
         └─ evaluation/resilience.py (exponential backoff + jitter, Retry-After, RateLimiter, circuit breaker)
                              │
                              ▼
results.py -> results/run_<ts>/{<dataset>_results.json, final_results.json} + atomic results/history.json
```

### 4. GitHub MCP Q&A Flow (`scripts/github_chat.py` → `mcp_github/agent.py`)
```text
Prompt -> length & risk_scan(FULL_RULES) -> GitHubMcpClient.session(X-MCP-Readonly: true)
  -> list_tools() -> HR_TOOL_ALLOWLIST -> detect_shadowing + SHA-256 baseline + sanitize_description
  -> GeminiSdkModel loop (max 8 turns, token budget, rate limit)
      -> per tool call: duplicate guard -> rug-pull re-hash -> args_policy_gate (owner/repo/query pin)
         -> deny/write policy -> call_tool() -> risk_scan(OUTPUT_SCAN_RULES) -> redact_secrets
         -> truncate -> <tool_output> wrap
  -> Final answer: redact_secrets + risk_scan -> AgentAnswer(text, audit, tokens)
```

---

## Verified Discrepancies & Latent Issues (Static Analysis Findings)

| Area | File & Lines | Verified Finding |
| :--- | :--- | :--- |
| Model resolution | `src/project6_1/domains/infrastructure/llm/base.py#L27-L28` | `BaseLangChainLLM.__init__` sets `self._model_name = self._get_configured_model_name()` and immediately overwrites it with `self._resolve_model_name()` (`self._settings.llm_model or self.DEFAULT_MODEL`), ignoring provider-specific `*_model` fields whenever `LLM_MODEL` has its default (`"gpt-4o-mini"`). |
| Makefile entry | `Makefile#L15` | `ENTRY ?= src/app/main.py` does not exist; the real entry point is `uv run python -m project6_1` (or `scripts/chat.py`). |
| Duplicate `example.env` | `example.env#L1-L260` | Lines 1–122 are duplicated in lines 124–260; GitHub MCP variables only appear in the second half. |
| Orphaned / duplicate files | `llm/novitia_chat.py`, `mcp_github/guard.py`, `tests/test_mcp_agent.py` | Unregistered/duplicate modules (`novitia_chat.py` duplicates `openrouter_chat.py`; `mcp_github/guard.py` duplicates `core/security/guard.py`; `tests/test_mcp_agent.py` duplicates `tests/unit/test_mcp_agent.py`). |
| `check_vercel_embed.py` | `scripts/check_vercel_embed.py#L67` | Asserts `type(embed).__name__ == "VercelEmbeddingModel"`, which fails when `EMBED_CACHE_ENABLED=true` (default) because `build_embed()` returns `CachedEmbed`. |
| `ingest_demo.py` | `scripts/ingest_demo.py#L150` | Checks `"page_ocr" in kinds`, whereas `PdfLoader._ocr_page()` emits `kind="ocr"`. |
| `tests/unit/verify_embedding.py` | `tests/unit/verify_embedding.py#L8` | Uses `Path(__file__).resolve().parent / "src"` (missing `.parent.parent`), pointing to `tests/unit/src`. |
| `scripts/upload.py` indexing | `scripts/upload.py#L80-L109` | Implements its own `_index_chunks()` loop instead of calling `IngestionService.ingest_and_index()`, bypassing transactional rollback. |
| `CohereReranker` index semantics | `reranker/cohere_rerank.py#L58` vs `scripts/chat.py#L194` | `CohereReranker` sets `index = rank` (sequential `0..top_k-1`), while `scripts/chat.py` indexes `results[r["index"]]` expecting original candidate indices. |
| `SUMMARIZER_MODEL` wiring | `core/dependency/providers.py#L94` | `get_query_summarizer()` passes `build_llm(settings)` (primary `LLM_MODEL`) without overriding with `settings.summarizer_model`. |
| Log vs Guard redaction | `core/logging/setup.py#L37-L43` vs `core/security/guard.py#L37-L46` | `setup.py` defines its own 5 regexes instead of importing `guard.SECRET_PATTERNS` (missing GitHub PAT and Google `AIza` patterns). |
| `tests/deepeval/` & `validate_golden_cases.py` | `tests/deepeval/*`, `scripts/validate_golden_cases.py` | All code lines are currently commented out. |

---

## How to Run (Repository Quick Commands)
```bash
# Bootstrap environment (Python 3.12 + uv + .venv)
make setup

# Run startup health checks
uv run python -m project6_1

# Run full offline smoke test (no API keys / no Docker)
uv run python scripts/verify_all.py

# Run quality gates: Ruff lint + format check, Pyright strict, pytest
make lint
make pyright
make test
make check
```
