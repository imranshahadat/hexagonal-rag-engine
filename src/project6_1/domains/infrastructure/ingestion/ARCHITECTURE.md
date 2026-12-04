# `src/project6_1/domains/infrastructure/ingestion/` — Document Ingestion Pipeline

## Purpose
Implements the full RAG document ingestion pipeline: secure upload staging (path traversal protection, binary magic-byte verification, SSRF-hardened HTTPS fetching), multi-format parsing (PDF with table extraction + optional Tesseract OCR, DOCX sections/tables, TXT/MD/JSON/CSV/TSV/HTML), table-aware recursive chunking, and batch-transactional embedding + vector-store indexing with best-effort rollback.

## File-by-File Breakdown

| File | Key Symbols | Inputs / Outputs | Role |
| :--- | :--- | :--- | :--- |
| `__init__.py` | Re-exports `IngestionService`, `PdfLoader`, `RecursiveSplitter`, `available_loaders`, `build_loader`, `build_splitter`, `stage_upload` | Package facade | Public export surface. |
| `shared.py` | `document_id()`, `file_fingerprint()`, `point_id_from()`, `suffix_of()`, `rows_to_markdown()`, `sanitize_filename()` | Paths, raw text, table rows, IDs → deterministic IDs / safe filenames / GFM tables. | Content-fingerprinted SHA-1 IDs (32-hex), UUID normalization (`point_id_from` handles dashed UUIDs, 32-hex, or deterministic UUIDv5), collision-safe filename sanitization. |
| `upload.py` | `stage_upload()`, `validate_url_safety()`, `_check_magic_bytes()`, `_is_public_host()`, `_RedirectGuard`, `_MAGIC_SIGNATURES` | Local file, directory, raw `bytes`, or `https://` URL → `list[SourceFile]`. | Copies files into `INGEST_UPLOAD_DIR`, enforces `INGEST_MAX_FILE_MB`, checks PDF (`%PDF-`) and DOCX (`PK\x03\x04` etc.) magic bytes, and blocks SSRF (https-only, no credentials, public IPs/DNS only, every redirect hop re-checked). |
| `factory.py` | `LOADER_REGISTRY` (`pdf`, `docx`, `txt`, `md`, `markdown`, `csv`, `tsv`, `json`, `html`, `htm`), `build_loader()`, `available_loaders()`, `build_splitter()` | Extension / `AppSettings` → `BaseLoader` or `RecursiveSplitter`. | Single registry shared by both `upload.py` and `service.py` so only loadable file types can be staged. |
| `pdf_loader.py` | `PdfLoader(BaseLoader)` (`load()`, `_load_page()`, `_ocr_page()`, `_extract_text()`), `_inside_any_table()`, `_pad()` | Staged PDF `SourceFile` → page-ordered `list[Document]`. | Extracts ruled/borderless tables via `pymupdf` (`kind="table"`), non-table text blocks in reading order (`kind="text"`), and falls back to `pytesseract` + `PIL.Image` OCR (`kind="ocr"`) on image-only pages when `INGEST_ENABLE_OCR=true`. Logs unreadable pages loudly. |
| `docx_loader.py` | `DocxLoader(BaseLoader)` (`load()`) | Staged `.docx` `SourceFile` → `list[Document]`. | Walks body children in order via `python-docx`; groups paragraphs under heading metadata (`section`), flushes at `_FLUSH_CHARS = 1000`, emits tables as markdown (`kind="table"`). |
| `text_loader.py` | `_TextLoaderBase`, `TextLoader`, `JsonLoader`, `CsvLoader`, `HtmlLoader`, `_HtmlContentParser`, `_decode()` | Staged plain-text/structured files → `list[Document]`. | UTF-8/latin-1 decoding; CSV/TSV grouped into 200-row markdown tables; HTML strips `<script>`/`<style>`/`<head>` and extracts visible text + `<table>` grids. |
| `splitter.py` | `RecursiveSplitter(BaseSplitter)` (`split()`, `_split_text()`, `_split_table()`, `_merge()`, `_overlap_tail()`) | `list[Document]` → `list[Chunk]`. | Splits text on `("\n\n", "\n", ". ", " ", "")` with overlap (`ingest_chunk_size`, `ingest_chunk_overlap`); splits large markdown tables by rows while repeating header + divider on every chunk. |
| `service.py` | `IngestionService` (`upload()`, `load()`, `split()`, `ingest()`, `async ingest_and_index()`, `_rollback_index()`, `_embed_chunk()`) | Source + optional injected `BaseEmbed` / `BaseVectorStore` → `IngestionResult`. | Orchestrates local pipeline (offloaded via `asyncio.to_thread` in `ingest_and_index`), embeds in `INGEST_BATCH_SIZE` batches, converts IDs via `point_id_from()`, and deletes already-upserted points if any batch fails before raising `IndexingError`. |

> **Subtle Detail:** `factory.py::build_loader()` accepts `settings` but calls `loader_class()` with no arguments. `PdfLoader.__init__(settings=None)` therefore falls back to `get_settings()` (which works with `.env`, though explicit custom `AppSettings` passed to `IngestionService(settings)` is not forwarded into `PdfLoader`).

## Connections & Data Flow
- **Upstream callers:** `scripts/upload.py`, `scripts/ingest_demo.py`, `scripts/verify_all.py`, `tests/unit/test_ingestion_service.py`, `tests/unit/test_ingestion_splitter.py`, `tests/unit/test_guard.py`, `tests/integration/test_integration_pipeline.py`.
- **Downstream calls:** `core/config/settings.py`, `core/exceptions/ingestion.py`, `core/logging/setup.py`, `domains/interfaces/{ingestion,embed,vector_store}/base.py`, lazy `domains/infrastructure/embed/factory.py` & `vector_store/factory.py`, `pymupdf`, `python-docx`, `pytesseract`, `PIL`.

## How to Run
```bash
# Run ingestion unit + integration tests (offline)
uv run pytest tests/unit/test_ingestion_service.py tests/unit/test_ingestion_splitter.py tests/integration/test_integration_pipeline.py -v

# Stage + parse + split a file locally (no API keys required)
uv run python scripts/upload.py ./mydoc/Imran.pdf --preview

# Full upload -> parse -> split -> embed -> Qdrant indexing
uv run python scripts/upload.py ./mydoc/ --index
```
