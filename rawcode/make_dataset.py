#!/usr/bin/env python3
"""Convert eval_dataset_source.json into eval_dataset.jsonl (Step 0).

The source file keeps the authoring-friendly format (one JSON document with
``dataset_name``, ``scoring_mode`` and a ``test_cases`` array). The runner
consumes JSONL with one test case per line:

    {"id": "E01", "question": "...", "expected_answer": "...", ...}

``ground_truth`` is copied into ``expected_answer``; every other field
(``id``, ``tier``, ``test_type``, ``maps_to_advanced_question``,
``expected_evidence_keywords``) is preserved as-is, because the retrieval
keyword scorer and the per-tier breakdown in evaluation_summary.py use them.

Usage:
    python make_dataset.py                      # reads eval_dataset_source.json
    python make_dataset.py --source other.json --output other.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent


def convert(source: Path, output: Path) -> int:
    """Read the source JSON document and write one JSONL line per test case."""
    data = json.loads(source.read_text(encoding="utf-8"))
    cases = data.get("test_cases")
    if not isinstance(cases, list) or not cases:
        sys.exit(f"✗ {source} has no non-empty 'test_cases' array")

    with output.open("w", encoding="utf-8") as fh:
        for case in cases:
            record = dict(case)
            record["expected_answer"] = record.pop("ground_truth", "")
            record["dataset_name"] = data.get("dataset_name", "")
            record["scoring_mode"] = data.get("scoring_mode", "")
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"✓ wrote {len(cases)} test cases to {output}")
    print(f"  dataset_name: {data.get('dataset_name', '(none)')}")
    print(f"  scoring_mode: {data.get('scoring_mode', '(none)')}")
    return len(cases)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build eval_dataset.jsonl from the source JSON.")
    parser.add_argument("--source", type=Path, default=SCRIPT_DIR / "eval_dataset_source.json")
    parser.add_argument("--output", type=Path, default=SCRIPT_DIR / "eval_dataset.jsonl")
    args = parser.parse_args()
    convert(args.source, args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
