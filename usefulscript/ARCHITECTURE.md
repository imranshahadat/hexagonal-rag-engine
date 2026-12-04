# `usefulscript/` — Quick-Reference Shell Snippets

## Purpose
Stores ad-hoc developer shell command examples for invoking the document upload and indexing CLI (`scripts/upload.py`).

## File-by-File Breakdown

| File | Type | Role |
| :--- | :--- | :--- |
| `runscriptd.sh` | Shell snippet (no shebang) | Lists 4 example `scripts/upload.py` invocations: indexing a directory (`./docs/ --index`), staging a single PDF (`./mydoc.pdf`), indexing a single PDF (`./mydoc.pdf --index`), and indexing a remote HTTPS PDF URL. Intended as copy-paste reference commands rather than an unattended batch script (none of `./docs/`, `./mydoc.pdf`, or `example.com/report.pdf` exist in the repo). |

## Connections & Data Flow
- **Upstream callers:** Manual developer reference.
- **Downstream targets:** `scripts/upload.py`.

## How to Run
```bash
# Run an actual upload/index command adapted from usefulscript/runscriptd.sh using uv:
uv run python scripts/upload.py ./mydoc/ --index
```
