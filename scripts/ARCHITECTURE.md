# `scripts/` — CLI Entry Points, Operational Utilities & Smoke Tests

## Purpose
Provides standalone runnable command-line tools for document upload/indexing, interactive RAG terminal chat, read-only GitHub MCP Q&A chat, ingestion demos, and offline/live smoke tests across providers. Every script prepends `src/` to `sys.path` so it works directly from the repository root.

## File-by-File Breakdown

| File | Key Symbols / CLI Flags | Inputs / Outputs | Role |
| :--- | :--- | :--- | :--- |
| `chat.py` | `RagChat`, `parse_session_filter()`, `run_onboard()`, `run_interactive()`, `main()`; flags: `-q/--question`; REPL commands: `/filter`, `/sources`, `/topk`, `/cache`, `/reset`, `/help`, `/quit` | Interactive prompt or `-q` question → grounded answer + source citations + pipeline stats. | Full interactive RAG pipeline: `[summarizer] -> embed -> [semantic cache (scope="chat-cli")] -> Qdrant search (with metadata filter) -> [Cohere rerank] -> sanitize_chunks + <untrusted_context> -> LLM -> redact_secrets -> cache store`. |
| `upload.py` | `human_size()`, `list_staged()`, `_index_chunks()`, `main()`; flags: `source`, `--index`, `--list`, `--supported`, `--preview` | File path, directory, or `https://` URL → staged files, parsed docs, chunks, and optional Qdrant upsert. | Terminal uploader for `IngestionService.ingest()`. Note: `--index` embeds and upserts in batches of `_INDEX_BATCH_SIZE = 16` directly via `_index_chunks()` (converting IDs with `uuid.UUID(hex=chunk["id"])`) instead of calling `IngestionService.ingest_and_index()`, so CLI `--index` does not perform transactional rollback. |
| `github_chat.py` | `_print_answer()`, `_one_shot()`, `_interactive()`, `main()`; flags: `-q/--question`; REPL commands: `/audit`, `/quit` | User question → guarded GitHub MCP answer + token counts + security audit trail. | Terminal CLI wrapper around `domains/infrastructure/mcp_github/agent.py::build_github_agent()`. |
| `verify_all.py` | `FakeEmbed`, `FakeLLM`, `EchoSummaryLLM`, `FakeReranker`, `run_offline()`, `run_live()`, `main()`; flags: `--live` | Default: offline end-to-end check with fakes, in-memory Qdrant, and `fakeredis`. `--live`: validates `.env` adapter construction and TCP reachability to Qdrant & Redis (zero paid API calls). | Primary end-to-end wiring verification script. |
| `ingest_demo.py` | `build_pdf()`, `build_docx()`, `build_csv()`, `build_html()`, `run()`, `main()` | Generates synthetic PDF (text + table + scanned page), DOCX, CSV, HTML in a temp dir and runs `IngestionService.ingest()`. | Interactive ingestion showcase. **Known bug:** line 150 checks `"page_ocr" in kinds`, whereas `PdfLoader._ocr_page()` emits `kind="ocr"`, causing that check to report `FAIL`. |
| `av.py` | `test_gemini_chat()`, `main()` | Calls `build_llm(get_settings()).generate(...)` with a fixed prompt. | Minimal live chat LLM smoke test. |
| `verify_gemini.py` | `_verify_embed()`, `_verify_chat()`, `main()`; optional positional text arg | Calls `build_embed()` and `build_llm()` against configured `.env` provider. | Live end-to-end smoke test for embedding + chat adapters. |
| `verify_reranker.py` | `_verify()`, `main()` | Calls `build_reranker().rerank(...)` on 5 fixed documents (`top_k=3`). | Live smoke test for the configured reranker (Cohere). |
| `check_vercel_embed.py` | `_StubOpenAIEmbeddings`, `_install_stub()`, `_remove_stub()` | Stubs `langchain_openai.OpenAIEmbeddings` and runs `build_embed()` with Vercel settings. | Offline Vercel embed verification. **Known bug:** line 67 asserts `type(embed).__name__ == "VercelEmbeddingModel"`, which fails when `EMBED_CACHE_ENABLED=true` (the default) because `build_embed()` returns `CachedEmbed`. |
| `validate_golden_cases.py` | *(Entire file commented out)* | Originally checked whether every `Golden_Retriver.json` case's `expected_evidence_keywords` co-occurred in a single `PdfLoader` + `RecursiveSplitter` chunk from `mydoc/`. | Currently inactive (no-op if executed) because all lines are commented out. |

## Connections & Data Flow
- **Upstream callers:** Developers, CI smoke tests, and `usefulscript/runscriptd.sh`.
- **Downstream calls:** `src/project6_1/` (`core/config`, `core/dependency`, `core/exceptions`, `core/security`, `domains/interfaces/*`, `domains/infrastructure/*`), `fakeredis`, `pymupdf`, `python-docx`, `qdrant-client`.

## How to Run
```bash
# Offline end-to-end pipeline verification (no API keys or Docker required)
uv run python scripts/verify_all.py

# Live .env & service reachability preflight (no paid API calls)
uv run python scripts/verify_all.py --live

# Upload & index documents into Qdrant
uv run python scripts/upload.py ./mydoc/ --index

# Interactive RAG chat / one-shot question
uv run python scripts/chat.py
uv run python scripts/chat.py -q "Summarize the uploaded document"

# Guarded read-only GitHub MCP Q&A chat
uv run python scripts/github_chat.py -q "List my repositories"

# Live provider smoke tests
uv run python scripts/verify_gemini.py
uv run python scripts/verify_reranker.py
uv run python scripts/av.py
```
