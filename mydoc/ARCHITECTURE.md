# `mydoc/` — Source Corpus Documents

## Purpose
Stores raw source PDF documents intended for ingestion into the Qdrant knowledge base (via `scripts/upload.py ./mydoc/ --index`) so the RAG chat CLI (`scripts/chat.py`) and evaluation datasets (`golden_dataset/*.json`) have indexed content to query.

## File-by-File Breakdown

| File | Type | Role |
| :--- | :--- | :--- |
| `n2622546.pdf` | PDF (UN Security Council report `S/2026/728`) | Primary corpus document on children and armed conflict in Afghanistan (1 Jan 2023 – 31 Dec 2025) referenced by both `golden_dataset/afghanistan_caac_s_2026_728_eval.json` and `golden_dataset/Golden_Retriver.json`. |
| `Imran.pdf` | PDF (Resume / CV) | Secondary corpus document referenced by CV retrieval cases in `golden_dataset/Golden_Retriver.json`. |
| `RAG Application Requirements Clarification Worksheet.pdf` | PDF | Project requirements specification worksheet (also staged as `uploads/RAG-Application-Requirements-Clarification-Worksheet.pdf`). |
| `README.md` | Markdown | Delivery notes for the `deep_evals_matric` evaluation harness (describes `results/` layout, `--sync-history`, and CLI invocations; note that `--judge mock` mentioned in line 56 is outdated — `JudgeProvider` only supports `auto`, `cent`, `openrouter`, and `vercel`). |

## Connections & Data Flow
- **Upstream callers:** Read by `scripts/upload.py` (when passed `./mydoc/`) and referenced as `--docs-dir` default in `scripts/validate_golden_cases.py` (currently commented out).
- **Downstream targets:** Copied into `uploads/` by `stage_upload()`, parsed by `PdfLoader`, chunked by `RecursiveSplitter`, embedded via `build_embed()`, and upserted into Qdrant (`QDRANT_COLLECTION`).

## How to Run
```bash
# Preview ingestion of mydoc/ without calling remote embed/Qdrant APIs
uv run python scripts/upload.py ./mydoc/ --preview

# Ingest and index all supported files in mydoc/ into Qdrant
uv run python scripts/upload.py ./mydoc/ --index
```
