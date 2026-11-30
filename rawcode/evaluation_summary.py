#!/usr/bin/env python3
"""Step 3 — The Summary: averages and pass rates in the terminal.

Reads evaluated_results.jsonl (from eval_all_metrics_fast.py) and prints a
clean table per metric category:

    Metric                        Avg Score   Passed / Total   Pass Rate %

Pass rule: score >= threshold, where the threshold is the one stored with
each metric (0.5 for contextual relevancy, 0.7 elsewhere, matching the
deepeval metric configuration). Override with --threshold.

Also prints a per-tier breakdown for the retrieval-keyword scorer (the
dataset's retrieval_only scoring_mode) and reports the E23 negative
control separately, since it intentionally carries no keywords.

Usage:
    python evaluation_summary.py
    python evaluation_summary.py --results evaluated_results.jsonl --threshold 0.7
    python evaluation_summary.py --json          # machine-readable output
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import OrderedDict
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from eval_common import METRIC_CATALOG, aggregate_metrics, load_jsonl  # noqa: E402

DEFAULT_THRESHOLD = 0.7


def _scores_for(records: list[dict[str, Any]], key: str) -> list[float]:
    """All non-null scores for one metric key across records."""
    out: list[float] = []
    for record in records:
        detail = (record.get("score_details") or {}).get(key) or {}
        score = detail.get("score") if key == "retrieval_keyword" else record.get(key)
        if score is not None:
            out.append(float(score))
    return out


def summary(records: list[dict[str, Any]], threshold_override: float | None) -> dict[str, Any]:
    """Compute the full summary structure (used by the printer and --json)."""
    agg = aggregate_metrics(records)

    # Only metrics that were actually scored at least once appear in the table.
    metrics = OrderedDict()
    for key, stats in agg.items():
        if stats["total"] or stats["unscored_count"]:
            entry = dict(stats)
            if threshold_override is not None:
                entry["threshold"] = threshold_override
                entry["pass_rate"] = None  # recomputed below
            metrics[key] = entry

    if threshold_override is not None:
        # Re-aggregate successes against the overridden threshold.
        for key in metrics:
            passed = 0
            total = 0
            for record in records:
                details = record.get("score_details") or {}
                detail = details.get(key) or {}
                score = detail.get("score") if key == "retrieval_keyword" else record.get(key)
                if score is None:
                    continue
                total += 1
                if float(score) >= threshold_override:
                    passed += 1
            metrics[key]["passed"] = passed
            metrics[key]["total"] = total
            metrics[key]["pass_rate"] = round(passed / total, 4) if total else None
            scores = _scores_for(records, key)
            metrics[key]["average_score"] = (
                round(sum(scores) / len(scores), 4) if scores else None
            )

    # Per-tier breakdown of the retrieval-keyword scorer.
    tiers: dict[str, dict[str, int]] = {}
    negative_controls: list[dict[str, Any]] = []
    for record in records:
        tier = str(record.get("tier") or "unknown")
        bucket = tiers.setdefault(tier, {"cases": 0, "applicable": 0, "passed": 0})
        detail = (record.get("score_details") or {}).get("retrieval_keyword") or {}
        bucket["cases"] += 1
        if detail.get("applicable") is False:
            negative_controls.append(
                {
                    "id": record.get("id"),
                    "question": record.get("question"),
                    "note": detail.get("reason", "no expected_evidence_keywords"),
                    "chunks_retrieved": len(record.get("context") or []),
                }
            )
            continue
        if detail.get("score") is not None:
            bucket["applicable"] += 1
            if detail.get("pass"):
                bucket["passed"] += 1

    scored_any = [m for m in metrics.values() if m["total"]]
    overall = {
        "cases": len(records),
        "metrics_scored": len(scored_any),
        "average_of_averages": (
            round(
                sum(m["average_score"] for m in scored_any) / len(scored_any), 4
            )
            if scored_any
            else None
        ),
    }
    run_config = records[0].get("run_config") or {} if records else {}
    return {
        "run_config": run_config,
        "metrics": metrics,
        "tiers": tiers,
        "negative_controls": negative_controls,
        "overall": overall,
    }


def print_report(data: dict[str, Any]) -> None:
    run = data.get("run_config") or {}
    print("=" * 78)
    print("EVALUATION SUMMARY")
    if run:
        title = run.get("experiment_name") or "(unnamed)"
        meta = ", ".join(
            f"{k}={run[k]}" for k in ("mode", "top_k", "llm_provider", "llm_model", "agent")
            if run.get(k) is not None
        )
        print(f"  {title}   [{meta}]")
    print("=" * 78)

    header = f"  {'Metric':<42}{'Avg Score':>10}  {'Passed/Total':>13}  {'Pass Rate %':>11}"
    print(header)
    print("  " + "-" * (len(header) - 2))

    current_category = None
    for key, m in data["metrics"].items():
        if m["total"] == 0 and m["unscored_count"] == 0:
            continue
        if m["category"] != current_category:
            current_category = m["category"]
            print(f"  [{current_category}]")
        if m["total"] == 0:
            note = "not applicable (negative control)" if key == "retrieval_keyword" else "not scored"
            print(f"    {m['display_name']:<42}{'—':>10}  {'—':>13}  {'—':>11}   ({note})")
            continue
        print(
            f"    {m['display_name']:<42}"
            f"{m['average_score']:>10.3f}  "
            f"{m['passed']:>6}/{m['total']:<6}  "
            f"{m['pass_rate'] * 100:>10.1f}%"
        )
    print("  " + "-" * (len(header) - 2))

    overall = data["overall"]
    print(
        f"  cases: {overall['cases']}   metrics scored: {overall['metrics_scored']}   "
        f"grand mean of avg scores: {overall['average_of_averages'] if overall['average_of_averages'] is not None else '—'}"
    )

    print("\n  Per-tier retrieval-keyword pass rate (dataset scoring_mode):")
    for tier, bucket in data["tiers"].items():
        applicable = bucket["applicable"]
        rate = f"{bucket['passed'] / applicable * 100:.1f}%" if applicable else "n/a"
        print(
            f"    {tier:<32} {bucket['passed']}/{applicable} applicable   {rate}"
            f"   ({bucket['cases']} cases incl. controls)"
        )

    if data["negative_controls"]:
        print("\n  Negative control(s) — excluded from scoring by design:")
        for nc in data["negative_controls"]:
            print(
                f"    [{nc['id']}] {nc['question'][:70]}…  chunks retrieved: "
                f"{nc['chunks_retrieved']}"
            )
    print()


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="evaluation_summary.py",
        description="Step 3: print averages and pass rates from evaluated_results.jsonl",
    )
    parser.add_argument("--results", type=Path, default=SCRIPT_DIR / "evaluated_results.jsonl")
    parser.add_argument("--threshold", type=float, default=None,
                        help="override the pass threshold for every metric (default: "
                             "each metric's stored threshold, 0.7 by default)")
    parser.add_argument("--json", action="store_true", help="print the summary as JSON")
    args = parser.parse_args()

    if not args.results.is_file():
        sys.exit(f"✗ {args.results} not found — run eval_all_metrics_fast.py (Step 2) first.")

    records = load_jsonl(args.results)
    data = summary(records, args.threshold)
    if args.json:
        print(json.dumps(data, ensure_ascii=False, indent=2))
    else:
        print_report(data)
    return 0


if __name__ == "__main__":
    sys.exit(main())
