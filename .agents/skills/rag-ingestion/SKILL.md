---
name: rag-ingestion
description: >-
  Use when adding or modifying document upload staging, SSRF/magic-byte checks,
  file loaders (PDF/OCR, DOCX, TXT/MD/JSON/CSV/HTML), RecursiveSplitter, or
  batch-transactional indexing and rollback in `llm_fabric_errors`.
---

# Skill: RAG Document Ingestion Pipeline (`llm_fabric_errors`)

## Exact Files Owned by This Workflow

- **Ports:** `src/project6_1/domains/interfaces/ingestion/base.py` (`SourceFile`, `Document`, `Chunk`, `IngestionResult`, `BaseLoader`, `BaseSplitter`)
- **Exceptions:** `src/project6_1/core/exceptions/ingestion.py` (`IngestionError`, `UnsupportedFileTypeError`, `FileTooLargeError`, `UploadStagingError`, `DocumentLoadError`, `IndexingError`)
- **Staging & Security:** `src/project6_1/domains/infrastructure/ingestion/upload.py` (`stage_upload`, `validate_url_safety`, `_MAGIC_SIGNATURES`, `_RedirectGuard`)
- **Shared Helpers:** `src/project6_1/domains/infrastructure/ingestion/shared.py` (`document_id`, `file_fingerprint`, `point_id_from`, `suffix_of`, `rows_to_markdown`, `sanitize_filename`)
- **Factory:** `src/project6_1/domains/infrastructure/ingestion/factory.py` (`LOADER_REGISTRY`, `build_loader`, `available_loaders`, `build_splitter`)
- **Loaders:** `pdf_loader.py` (`PdfLoader`, PyMuPDF + optional `pytesseract` OCR), `docx_loader.py` (`DocxLoader`), `text_loader.py` (`TextLoader`, `JsonLoader`, `CsvLoader`, `HtmlLoader`)
- **Splitter:** `splitter.py` (`RecursiveSplitter` — text separators + markdown table header repetition)
- **Orchestrator:** `service.py` (`IngestionService.ingest()` and `async ingest_and_index()` with `_rollback_index()`)
- **CLI:** `scripts/upload.py`, `scripts/ingest_demo.py`

## Exact Checklist: Add a New File Format Loader (e.g., `.pptx` or `.xlsx`)

1. **Create loader:** `src/project6_1/domains/infrastructure/ingestion/<fmt>_loader.py`:
   - Subclass `BaseLoader`, define `supported_extensions = ("pptx",)`.
   - Compute `self._identity = file_fingerprint(source["path"])` inside `load()`.
   - Return `list[Document]` with deterministic IDs via `document_id(..., identity=self._identity)` and metadata keys `source`, `file_type`, `kind` (`"text"` | `"table"` | `"ocr"`), plus 1-based `page` when paged.
   - Return `[]` for empty files; raise `DocumentLoadError` for corrupt/unreadable files.
2. **Register extension:** Add `"<ext>": <LoaderClass>` to `LOADER_REGISTRY` in `ingestion/factory.py`. (`upload.py::stage_upload()` reads `LOADER_REGISTRY` automatically.)
3. **Binary magic bytes (if binary format):** Add file header prefix(es) to `_MAGIC_SIGNATURES` in `ingestion/upload.py` (e.g., OOXML zip `b"PK\x03\x04"`).
4. **Tests:** Add staging + loader + end-to-end tests in `tests/unit/test_ingestion_service.py` and `tests/integration/test_integration_pipeline.py`.

## Strict Invariants & Known Gotchas

- **Security controls in `upload.py`:** Never relax path-traversal checks (`sanitize_filename` + resolved-parent check), binary magic-byte checks, or `validate_url_safety` (https-only, no `user:pass@`, public IPs/DNS only, every redirect hop re-validated via `_RedirectGuard`).
- **Transactional rollback (`service.py`):** `ingest_and_index()` offloads `self.ingest()` to `asyncio.to_thread`, embeds in `INGEST_BATCH_SIZE` chunks, normalizes IDs via `point_id_from()`, and deletes all `upserted_ids` on failure before raising `IndexingError` (without letting a `delete()` error mask the original failure).
- **Known gotcha — `build_loader()` ignores `settings` (`factory.py#L34-L45`):** `loader_class()` is called with no args, so `PdfLoader` falls back to `get_settings()` instead of a custom `AppSettings` passed to `IngestionService(settings)`.
- **Known gotcha — `scripts/upload.py` bypasses rollback:** `scripts/upload.py --index` runs its own `_index_chunks()` loop instead of calling `IngestionService.ingest_and_index()`.
- **Known gotcha — `scripts/ingest_demo.py#L150`:** Checks `"page_ocr" in kinds`, whereas `PdfLoader._ocr_page()` sets `kind="ocr"`.

## Verification Commands

```bash
uv run pytest tests/unit/test_ingestion_service.py tests/unit/test_ingestion_splitter.py tests/unit/test_guard.py tests/integration/test_integration_pipeline.py -v
uv run python scripts/upload.py ./mydoc/Imran.pdf --preview
```
