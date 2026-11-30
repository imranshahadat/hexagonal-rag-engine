# #!/usr/bin/env python
# """Validate golden-dataset cases against the real chunked corpus.

# Reproduces the ingestion text path exactly (PdfLoader -> RecursiveSplitter
# with the configured chunk size/overlap) without any embedding or vector
# store, then checks each case's ``expected_evidence_keywords`` with the same
# rule the harness applies to retrieved context (ALL keywords must be
# substrings of ONE chunk).

# A case whose keywords never co-occur in a single chunk is UNSATISFIABLE:
# no retriever — semantic, keyword or oracle — could ever pass it, so the
# dataset must be fixed before the evaluation results mean anything.

# Usage (from the repository root, project virtualenv active):

#     python scripts/validate_golden_cases.py
#     python scripts/validate_golden_cases.py --dataset path/to/Golden_Retriver.json

# Exit code 0 when every scored case is satisfiable, 1 otherwise.
# """

# from __future__ import annotations

# import argparse
# import json
# import sys
# from pathlib import Path

# REPO_ROOT = Path(__file__).resolve().parent.parent
# sys.path.insert(0, str(REPO_ROOT / "src"))

# from project6_1.core.config.settings import AppSettings
# from project6_1.domains.infrastructure.ingestion.pdf_loader import PdfLoader
# from project6_1.domains.infrastructure.ingestion.splitter import RecursiveSplitter
# from project6_1.domains.interfaces.ingestion.base import Document, SourceFile


# def build_chunks(docs_dir: Path) -> list[dict]:
#     """Load and split every PDF in ``docs_dir`` with the app's components."""
#     settings = AppSettings()
#     print(f"chunk_size={settings.ingest_chunk_size} overlap={settings.ingest_chunk_overlap}")
#     files = [
#         SourceFile(
#             path=str(path),
#             filename=path.name,
#             file_type="pdf",
#             size_bytes=path.stat().st_size,
#         )
#         for path in sorted(docs_dir.glob("*.pdf"))
#     ]
#     documents: list[Document] = []
#     for source in files:
#         documents.extend(PdfLoader(settings).load(source))
#     return RecursiveSplitter(settings).split(documents)


# def keyword_in_corpus(keyword: str, chunks: list[dict]) -> bool:
#     lowered = keyword.lower()
#     return any(lowered in chunk["text"].lower() for chunk in chunks)


# def main() -> int:
#     parser = argparse.ArgumentParser(description=__doc__)
#     parser.add_argument(
#         "--dataset",
#         type=Path,
#         default=REPO_ROOT / "golden_dataset" / "Golden_Retriver.json",
#         help="Golden dataset JSON to validate",
#     )
#     parser.add_argument(
#         "--docs-dir",
#         type=Path,
#         default=REPO_ROOT / "mydoc",
#         help="Directory of source PDFs that get ingested",
#     )
#     args = parser.parse_args()

#     chunks = build_chunks(args.docs_dir)
#     print(f"total chunks: {len(chunks)}")
#     per_source: dict[str, int] = {}
#     for chunk in chunks:
#         src = str(chunk["metadata"].get("source", "?"))
#         per_source[src] = per_source.get(src, 0) + 1
#     for src, count in sorted(per_source.items()):
#         lengths = [len(c["text"]) for c in chunks if str(c["metadata"].get("source")) == src]
#         print(f"  {src}: {count} chunks, len {min(lengths)}-{max(lengths)}")
#     print()

#     golden = json.loads(args.dataset.read_text())
#     verdicts: list[tuple[str, bool]] = []
#     for case in golden["test_cases"]:
#         cid = case["id"]
#         keywords = case["expected_evidence_keywords"]
#         if not keywords:
#             print(f"{cid}: negative control (no keywords) - unscored by design")
#             verdicts.append((cid, True))
#             continue
#         matches = [c for c in chunks if all(k.lower() in c["text"].lower() for k in keywords)]
#         missing_anywhere = [k for k in keywords if not keyword_in_corpus(k, chunks)]
#         if matches:
#             first = matches[0]
#             meta = first["metadata"]
#             text = first["text"]
#             anchor = min(
#                 (text.lower().find(k.lower()) for k in keywords if k.lower() in text.lower()),
#                 default=0,
#             )
#             excerpt = text[max(0, anchor - 60) : anchor + 140].replace("\n", " ")
#             print(
#                 f"{cid}: OK - {len(matches)} chunk(s) contain ALL keywords "
#                 f"(e.g. page {meta.get('page')} of {Path(str(meta.get('source'))).name})"
#             )
#             print(f"      ...{excerpt}...")
#             verdicts.append((cid, True))
#         else:
#             why = (
#                 f"keywords absent from ENTIRE corpus: {missing_anywhere}"
#                 if missing_anywhere
#                 else "keywords exist in corpus but never co-occur in ONE chunk"
#             )
#             print(f"{cid}: *** UNSATISFIABLE *** - {why}")
#             for k in keywords:
#                 pages = sorted(
#                     {c["metadata"].get("page") for c in chunks if k.lower() in c["text"].lower()}
#                 )
#                 print(f"      {k!r} appears in chunks on pages: {pages}")
#             verdicts.append((cid, False))
#         print()

#     bad = [cid for cid, ok in verdicts if not ok]
#     print("=" * 60)
#     print(
#         f"cases: {len(verdicts)}  satisfiable: {len(verdicts) - len(bad)}  "
#         f"unsatisfiable: {len(bad)}"
#     )
#     if bad:
#         print("must fix:", ", ".join(bad))
#         return 1
#     return 0


# if __name__ == "__main__":
#     raise SystemExit(main())
