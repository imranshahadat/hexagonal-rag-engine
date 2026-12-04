# `uploads/` — Staged Document Uploads Directory

## Purpose
Default staging destination (`INGEST_UPLOAD_DIR="uploads"` in `AppSettings`) where `domains/infrastructure/ingestion/upload.py::stage_upload()` copies local files, saves uploaded bytes, and downloads verified HTTPS files after filename sanitization, size checks, and binary magic-byte verification. Mounted into the `app` container at `/app/uploads` by `docker-compose.yml`.

## File-by-File Breakdown

| File | Role |
| :--- | :--- |
| `RAG-Application-Requirements-Clarification-Worksheet.pdf` | Previously staged copy of `mydoc/RAG Application Requirements Clarification Worksheet.pdf` (spaces sanitized to hyphens by `sanitize_filename()`). |

## Connections & Data Flow
- **Upstream writers:** `src/project6_1/domains/infrastructure/ingestion/upload.py::stage_upload()` (called by `IngestionService.upload()` / `scripts/upload.py`).
- **Upstream readers:** `scripts/upload.py --list` (lists staged files and sizes) and `BaseLoader.load()` implementations (`PdfLoader`, `DocxLoader`, `TextLoader`, etc.).
- **Docker volume mount:** `./uploads:/app/uploads` in `docker-compose.yml`.

## How to Run
```bash
# List currently staged files in INGEST_UPLOAD_DIR
uv run python scripts/upload.py --list

# Stage a new file into uploads/ (without remote indexing)
uv run python scripts/upload.py ./mydoc/Imran.pdf
```
