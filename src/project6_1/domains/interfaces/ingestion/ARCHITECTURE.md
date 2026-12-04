# `src/project6_1/domains/interfaces/ingestion/` — Document Ingestion Ports

## Purpose
Defines the domain contracts and data transfer structures for the three local stages of RAG document ingestion: upload staging (`SourceFile`), parsing (`BaseLoader` → `Document`), and chunking (`BaseSplitter` → `Chunk`), aggregated into `IngestionResult`.

## File-by-File Breakdown

| File | Symbols | Inputs / Outputs | Role |
| :--- | :--- | :--- | :--- |
| `__init__.py` | Re-exports `BaseLoader`, `BaseSplitter`, `Chunk`, `Document`, `IngestionResult`, `SourceFile` | Package facade | Clean public import surface for ingestion ports. |
| `base.py` | `SourceFile` (`TypedDict`) | `path: str`, `filename: str`, `file_type: str`, `size_bytes: int` | Validated staged file ready for a loader. |
| `base.py` | `Document` (`TypedDict`) | `id: str`, `content: str`, `metadata: dict[str, Any]` | Normalized extracted unit (text block, markdown table, or OCR page) carrying `source`, `file_type`, `kind`, and optional `page`. |
| `base.py` | `Chunk` (`TypedDict`) | `id: str`, `text: str`, `metadata: dict[str, Any]` | Retrieval-ready slice of a `Document`, enriched with `parent_document_id`, `chunk_index`, and `chunk_count`. |
| `base.py` | `IngestionResult` (`TypedDict`) | `files`, `documents`, `chunks`, `warnings` | Summary payload returned by `IngestionService.ingest()` and `ingest_and_index()`. |
| `base.py` | `BaseLoader(ABC)` | Class attr `supported_extensions: tuple[str, ...] = ()`; abstract `load(source: SourceFile) -> list[Document]` | Contract for file-format parsers. Must return `[]` for empty files and raise `DocumentLoadError` for unreadable/corrupt files. |
| `base.py` | `BaseSplitter(ABC)` | Abstract `split(documents: list[Document]) -> list[Chunk]` | Contract for document chunkers. Must preserve document metadata on every chunk. |

## Connections & Data Flow
- **Upstream callers:** Implemented by `domains/infrastructure/ingestion/` (`pdf_loader.py`, `docx_loader.py`, `text_loader.py`, `splitter.py`) and orchestrated by `ingestion/service.py`, `ingestion/upload.py`, `ingestion/factory.py`, `scripts/upload.py`, and `tests/unit/test_ingestion_*.py`.
- **Downstream calls:** Standard library only (`abc`, `typing`).

## How to Run
```bash
# Run ingestion staging, splitter, and integration pipeline tests
uv run pytest tests/unit/test_ingestion_service.py tests/unit/test_ingestion_splitter.py tests/integration/test_integration_pipeline.py -v
```
