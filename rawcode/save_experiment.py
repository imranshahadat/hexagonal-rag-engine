#!/usr/bin/env python3
"""Step 4 — The Experiment Save: store a lightweight summary for future
comparison (your experiment_v1.jsonl).

Aggregates the averages from evaluated_results.jsonl (same logic as
evaluation_summary.py), adds metadata (experiment name, dataset name,
pipeline configuration) and writes ONE JSON object to the output file.

Note: the file ends in .jsonl but contains a single pretty-printed JSON
object per file — the same convention as the original workflow, chosen so
a dashboard can load one file = one experiment.

Usage:
    python save_experiment.py                          # -> experiment_v1.jsonl
    python save_experiment.py --name RAG_v2_k8 --output experiment_v2.jsonl
    python save_experiment.py --config-json '{"reranker": "off"}'
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from eval_common import load_jsonl  # noqa: E402
from evaluation_summary import _scores_for, summary  # noqa: E402


def build_experiment(
    records: list[dict[str, Any]],
    name: str,
    output_path: Path,
    extra_config: dict[str, Any],
    threshold: float | None,
) -> dict[str, Any]:
    data = summary(records, threshold)
    run = data.get("run_config") or {}

    configuration: dict[str, Any] = {
        "retriever_k": run.get("top_k"),
        "fetch_k": run.get("fetch_k"),
        "mode": run.get("mode"),
        "agent": run.get("agent_spec") or run.get("agent"),
        "llm_provider": run.get("llm_provider"),
        "llm_model": run.get("llm_model"),
        "embed_provider": run.get("embed_provider"),
        "vector_store": run.get("vector_store"),
        "reranker": run.get("reranker"),
        "summarizer_enabled": run.get("summarizer_enabled"),
        "semantic_cache": run.get("use_cache"),
    }
    configuration = {k: v for k, v in configuration.items() if v is not None}
    configuration.update(extra_config)

    # Metric rows: keep only metrics that scored at least once.
    metrics: dict[str, dict[str, Any]] = {}
    for key, m in data["metrics"].items():
        if not m["total"]:
            continue
        metrics[key] = {
            "category": m["category"],
            "display_name": m["display_name"],
            "average_score": m["average_score"],
            "passed": m["passed"],
            "total": m["total"],
            "pass_rate": m["pass_rate"],
            "threshold": m["threshold"],
        }

    rk = data["metrics"].get("retrieval_keyword") or {}
    negative_controls = data.get("negative_controls") or []

    return {
        "experiment_name": name,
        "dataset_name": run.get("dataset") or records[0].get("dataset_name") or "",
        "scoring_mode": records[0].get("scoring_mode") or "",
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_results": str(output_path.parent / "evaluated_results.jsonl"),
        "configuration": configuration,
        "overall": data["overall"],
        "metrics": metrics,
        "retrieval_only": (
            {
                "passed": rk.get("passed"),
                "total": rk.get("total"),
                "pass_rate": rk.get("pass_rate"),
                "rule": "PASS iff a chunk containing ALL expected_evidence_keywords appears in top-k",
            }
            if rk.get("total")
            else None
        ),
        "negative_controls": negative_controls,
        "notes": [
            "Scores ≥ threshold count as passed (0.5 contextual relevancy, "
            "0.7 for the others; binary metrics are 1.0/0.0).",
            "LLM-judge metrics are absent when the run was scored with "
            "--skip-llm-metrics (offline) or in retrieval-only mode.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="save_experiment.py",
        description="Step 4: save a one-JSON-object experiment summary for comparison",
    )
    parser.add_argument("--results", type=Path, default=SCRIPT_DIR / "evaluated_results.jsonl")
    parser.add_argument("--name", default=None,
                        help="experiment name (default: run_config's experiment_name, "
                             "e.g. RAG_v1_k3)")
    parser.add_argument("--output", type=Path, default=SCRIPT_DIR / "experiment_v1.jsonl")
    parser.add_argument("--config-json", default="{}",
                        help="extra configuration keys as a JSON string (or @file.json)")
    parser.add_argument("--threshold", type=float, default=None,
                        help="override the pass threshold used in the aggregation")
    args = parser.parse_args()

    if not args.results.is_file():
        sys.exit(f"✗ {args.results} not found — run eval_all_metrics_fast.py (Step 2) first.")

    extra_config: dict[str, Any] = {}
    raw_config = args.config_json
    if raw_config.startswith("@"):
        raw_config = Path(raw_config[1:]).read_text(encoding="utf-8")
    try:
        extra_config = json.loads(raw_config or "{}")
        if not isinstance(extra_config, dict):
            raise ValueError("must be a JSON object")
    except ValueError as exc:
        sys.exit(f"✗ --config-json is not a JSON object: {exc}")

    records = load_jsonl(args.results)
    name = args.name or (records[0].get("run_config") or {}).get("experiment_name") or "RAG_v1_k3"

    experiment = build_experiment(records, name, args.output, extra_config, args.threshold)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(experiment, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print(f"✓ experiment saved to {args.output}")
    print(f"  name: {experiment['experiment_name']}   dataset: {experiment['dataset_name']}")
    for key, m in experiment["metrics"].items():
        print(
            f"  {m['display_name']:<40} avg={m['average_score']}  "
            f"{m['passed']}/{m['total']} ({(m['pass_rate'] or 0) * 100:.1f}%)"
        )
    if experiment.get("retrieval_only"):
        ro = experiment["retrieval_only"]
        print(
            f"  retrieval_only: {ro['passed']}/{ro['total']} "
            f"({(ro['pass_rate'] or 0) * 100:.1f}%)"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
