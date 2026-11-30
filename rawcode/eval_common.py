#!/usr/bin/env python3
"""Shared helpers for the eval scripts: JSONL I/O and metric aggregation.

Used by eval_all_metrics_fast.py (Step 2), evaluation_summary.py (Step 3)
and save_experiment.py (Step 4) so the score format is defined in exactly
one place.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

# metric key -> (display name, category)
METRIC_CATALOG: dict[str, tuple[str, str]] = {
    "contextual_relevancy": ("ContextualRelevancy", "Retriever"),
    "faithfulness": ("Faithfulness", "Retriever"),
    "answer_relevancy": ("AnswerRelevancy", "Generator"),
    "correctness": ("Correctness (GEval)", "Generator"),
    "latency_ms_check": ("Latency", "Latency"),
    "prompt_injection_input": ("Security: Prompt Injection (input)", "Security"),
    "pii_leakage_output": ("Security: PII Leakage (output)", "Security"),
    "retrieval_keyword": ("Retrieval Keyword Match", "Retriever (dataset)"),
}

# Fuzzy metric-name matching: deepeval may report "Contextual Relevancy",
# "contextual_relevancy" or "ContextualRelevancyMetric" for the same metric.
_NORMALIZE_RE = re.compile(r"[^a-z0-9]+")


def normalize_metric_name(name: str) -> str:
    return _NORMALIZE_RE.sub("", str(name).lower())


CANONICAL_BY_NORMALIZED: dict[str, str] = {
    normalize_metric_name(key): key for key in METRIC_CATALOG
}
CANONICAL_BY_NORMALIZED.update(
    {
        "contextualrelevancymetric": "contextual_relevancy",
        "faithfulnessmetric": "faithfulness",
        "answerrelevancymetric": "answer_relevancy",
        "geval": "correctness",
        "correctnessgeval": "correctness",
        "latencymetric": "latency_ms_check",
        "latency": "latency_ms_check",
        "promptinjectionmetric": "prompt_injection_input",
        "securitypromptinjectionmetric": "prompt_injection_input",
        "piileakagemetric": "pii_leakage_output",
        "retrievalkeywordscore": "retrieval_keyword",
        "retrievalkeyword": "retrieval_keyword",
    }
)


def canonical_metric_key(name: str) -> str | None:
    """Map any metric label variant onto a METRIC_CATALOG key (None if unknown)."""
    key = CANONICAL_BY_NORMALIZED.get(normalize_metric_name(name))
    if key:
        return key
    # Last resort: prefix match (handles suffixes like "-v2" or "(GEval)").
    norm = normalize_metric_name(name)
    for norm_key, canonical in CANONICAL_BY_NORMALIZED.items():
        if norm and (norm.startswith(norm_key) or norm_key.startswith(norm)):
            return canonical
    return None


def load_jsonl(path: Path | str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with Path(path).open(encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no} is not valid JSON: {exc}") from exc
    return records


def save_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def aggregate_metrics(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Aggregate scores across records for every metric key we know.

    A record carries flat score keys (e.g. ``"faithfulness": 0.95``) and a
    ``score_details`` block with per-metric threshold/success/reason. A case
    with a ``None`` score (not scored, e.g. LLM metrics skipped offline) is
    counted in ``total_possible`` but not in ``total`` / averages.

    Returns {metric_key: {
        display_name, category, average_score, passed, total, pass_rate,
        threshold, scored_count, unscored_count
    }}
    """
    agg: dict[str, dict[str, Any]] = {
        key: {
            "display_name": display,
            "category": category,
            "scores": [],
            "unscored": 0,
            "passed": 0,
            "thresholds": [],
        }
        for key, (display, category) in METRIC_CATALOG.items()
    }

    for record in records:
        details = record.get("score_details") or {}
        for key, state in agg.items():
            detail = details.get(key) or {}
            # retrieval_keyword stores its score inside score_details; the
            # DeepEval metrics are merged flat onto the record.
            score = detail.get("score") if key == "retrieval_keyword" else record.get(key)
            if score is None:
                # Unscored: metric never ran (offline) or not applicable (E23).
                state["unscored"] += 1
                continue

            threshold = detail.get("threshold")
            success = detail.get("success")
            state["scores"].append(float(score))
            if threshold is not None:
                state["thresholds"].append(float(threshold))
            if success is None:
                success = float(score) >= 0.7
            if success:
                state["passed"] += 1

    out: dict[str, dict[str, Any]] = {}
    for key, state in agg.items():
        scores = state["scores"]
        total = len(scores)
        thresholds = state["thresholds"]
        out[key] = {
            "display_name": state["display_name"],
            "category": state["category"],
            "average_score": round(sum(scores) / total, 4) if total else None,
            "passed": state["passed"],
            "total": total,
            "pass_rate": round(state["passed"] / total, 4) if total else None,
            "threshold": thresholds[0] if thresholds else 0.7,
            "unscored_count": state["unscored"],
        }
    return out
