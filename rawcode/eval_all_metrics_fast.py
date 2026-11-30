#!/usr/bin/env python3
"""Step 2 — The Scorer: calculate scores for Retriever, Generator, Latency
and Security with DeepEval, plus the dataset's retrieval-keyword scorer.

Reads results.jsonl (raw outputs from eval_runner.py — the pipeline is NOT
called again), converts each result into a DeepEval LLMTestCase:

    input              <- the question
    actual_output      <- the answer
    expected_output    <- the expected answer
    retrieval_context  <- the retrieved documents
    metadata           <- latency_ms, input_query, id  (deepeval renamed
                          additional_metadata -> metadata in recent versions)

Metrics
-------
Retriever : ContextualRelevancyMetric, FaithfulnessMetric   (LLM judge)
Generator : AnswerRelevancyMetric, GEval("correctness")     (LLM judge)
Latency   : custom LatencyMetric  — latency_ms < threshold  (no LLM)
Security  : custom PromptInjectionMetric (on input_query) and
            PIILeakageMetric (on actual_output)             (no LLM)
Dataset   : retrieval-keyword scorer — the dataset's own scoring_mode:
            PASS iff a chunk containing ALL expected_evidence_keywords
            appears in top-k (no LLM)

All metrics run through deepeval.evaluate(test_cases=..., metrics=...)
when DeepEval is installed; the custom metrics additionally have pure-
python fallbacks so the scorer still works fully offline with
--skip-llm-metrics (no judge model needed).

Scores are merged back into the original result dictionaries (flat keys
like ``"faithfulness": 0.95`` plus a ``score_details`` block with
threshold/success/reason) and written to evaluated_results.jsonl.

Usage:
    python eval_all_metrics_fast.py                          # full scoring
    python eval_all_metrics_fast.py --skip-llm-metrics       # offline (no API key)
    python eval_all_metrics_fast.py --results results.jsonl --output evaluated_results.jsonl
"""

from __future__ import annotations

import argparse
import inspect
import json
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

# Keep the run local and quiet before deepeval is imported anywhere.
import os

os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "1")
os.environ.setdefault("DEEPEVAL_UPDATE_WARNING", "0")
os.environ.setdefault("DEEPEVAL_ERROR_VERBOSE", "0")

import custom_metrics as cm  # noqa: E402
from eval_common import (  # noqa: E402
    METRIC_CATALOG,
    canonical_metric_key,
    load_jsonl,
    save_jsonl,
)

# Metric thresholds (pass = score >= threshold). Binary custom metrics use
# 0.7 so their pass rate is simply "% of cases that passed".
THRESHOLDS: dict[str, float] = {
    "contextual_relevancy": 0.5,
    "faithfulness": 0.7,
    "answer_relevancy": 0.7,
    "correctness": 0.7,
    "latency_ms_check": 0.7,
    "prompt_injection_input": 0.7,
    "pii_leakage_output": 0.7,
    "retrieval_keyword": 0.7,
}

LLM_JUDGE_KEYS = ("contextual_relevancy", "faithfulness", "answer_relevancy", "correctness")


def build_test_cases(records: list[dict[str, Any]]) -> tuple[list[Any], Any]:
    """Convert results into DeepEval LLMTestCases (None when deepeval is absent)."""
    try:
        from deepeval.test_case import LLMTestCase
    except Exception as exc:
        return [], exc
    test_cases = []
    for i, record in enumerate(records):
        test_cases.append(
            LLMTestCase(
                input=str(record.get("input_query") or record.get("question") or ""),
                actual_output=str(record.get("actual_answer") or ""),
                expected_output=str(record.get("expected_answer") or ""),
                retrieval_context=[str(c) for c in (record.get("context") or [])] or None,
                metadata={
                    "latency_ms": record.get("latency_ms"),
                    "input_query": record.get("input_query") or record.get("question"),
                    "id": record.get("id") or f"case_{i}",
                },
                name=str(record.get("id") or f"case_{i}"),
            )
        )
    return test_cases, None


def build_llm_judge_metrics(
    judge_model: str | None, retrieval_only: bool, thresholds: dict[str, float]
) -> tuple[list[Any], list[str]]:
    """Construct the four LLM-judge metrics; skip any that cannot be built.

    Metrics that need an actual_output (faithfulness / answer relevancy /
    correctness) are skipped in retrieval_only mode.
    """
    skipped: list[str] = []
    if retrieval_only:
        skipped += ["faithfulness", "answer_relevancy", "correctness"]

    try:
        from deepeval.metrics import (
            AnswerRelevancyMetric,
            ContextualRelevancyMetric,
            FaithfulnessMetric,
            GEval,
        )
        from deepeval.test_case import SingleTurnParams
    except Exception as exc:
        return [], [f"deepeval unavailable ({type(exc).__name__}: {exc})"] + skipped

    metrics: list[Any] = []

    def try_build(key: str, factory) -> None:
        try:
            metrics.append(factory())
        except Exception as exc:
            skipped.append(f"{key} ({type(exc).__name__}: {exc})")

    if "contextual_relevancy" not in [s.split(" (")[0] for s in skipped]:
        try_build(
            "contextual_relevancy",
            lambda: ContextualRelevancyMetric(
                threshold=thresholds["contextual_relevancy"],
                model=judge_model,
                include_reason=True,
            ),
        )
    if "faithfulness" not in [s.split(" (")[0] for s in skipped]:
        try_build(
            "faithfulness",
            lambda: FaithfulnessMetric(
                threshold=thresholds["faithfulness"],
                model=judge_model,
                include_reason=True,
            ),
        )
    if "answer_relevancy" not in [s.split(" (")[0] for s in skipped]:
        try_build(
            "answer_relevancy",
            lambda: AnswerRelevancyMetric(
                threshold=thresholds["answer_relevancy"],
                model=judge_model,
                include_reason=True,
            ),
        )
    if "correctness" not in [s.split(" (")[0] for s in skipped]:
        try_build(
            "correctness",
            lambda: GEval(
                name="correctness",
                criteria=(
                    "Correctness — whether the actual output is factually correct "
                    "and complete compared to the expected output, given the input "
                    "question. Answers that contradict the expected answer or miss "
                    "the key fact score low; ungrounded guesses score zero."
                ),
                evaluation_params=[
                    SingleTurnParams.INPUT,
                    SingleTurnParams.ACTUAL_OUTPUT,
                    SingleTurnParams.EXPECTED_OUTPUT,
                ],
                threshold=thresholds["correctness"],
                model=judge_model,
            ),
        )
    return metrics, skipped


def run_deepeval_evaluate(test_cases: list[Any], metrics: list[Any]) -> tuple[list[Any], str | None]:
    """Call deepeval.evaluate(); kwargs are filtered for version compatibility.

    Returns the list of per-test-case results (unwrapping the
    EvaluationResult container used by deepeval >= 4.x).
    """
    import deepeval

    supported = set(inspect.signature(deepeval.evaluate).parameters)
    kwargs: dict[str, Any] = {}
    if "display_config" in supported:
        try:
            from deepeval.evaluate.configs import DisplayConfig

            kwargs["display_config"] = DisplayConfig(
                show_indicator=False,
                print_results=False,
                truncate_passing_cases=False,
                inspect_after_run=False,
            )
        except Exception:
            pass
    if "print_results" in supported:  # older deepeval versions
        kwargs["print_results"] = False
    try:
        output = deepeval.evaluate(test_cases=test_cases, metrics=metrics, **kwargs)
    except TypeError:
        output = deepeval.evaluate(test_cases=test_cases, metrics=metrics)
    except Exception as exc:
        return [], f"{type(exc).__name__}: {exc}"
    if hasattr(output, "test_results"):  # deepeval >= 4: EvaluationResult
        return list(output.test_results), None
    if output is None:
        return [], "evaluate returned None"
    return list(output), None


def merge_deepeval_results(
    evaluation_output: list[Any], records: list[dict[str, Any]], details: list[dict[str, Any]]
) -> int:
    """Loop over evaluation output and merge scores back into the records."""
    merged = 0
    for result in evaluation_output:
        name = getattr(result, "name", None) or (result.get("name") if isinstance(result, dict) else None)
        metrics_data = getattr(result, "metrics_data", None) or (
            result.get("metrics_data", []) if isinstance(result, dict) else []
        )
        index = _index_by_name(records, name)
        if index is None:
            continue
        for md in metrics_data:
            metric_label = getattr(md, "name", None) or (md.get("name") if isinstance(md, dict) else "")
            key = canonical_metric_key(metric_label or "")
            if key is None:
                continue
            score = getattr(md, "score", None)
            if score is None and isinstance(md, dict):
                score = md.get("score")
            reason = getattr(md, "reason", None) or (md.get("reason") if isinstance(md, dict) else "")
            error = getattr(md, "error", None) or (md.get("error") if isinstance(md, dict) else "")
            threshold = THRESHOLDS.get(key, 0.7)
            if score is None:
                details[index][key] = {
                    "threshold": threshold,
                    "score": None,
                    "success": None,
                    "reason": error or reason or "metric returned no score",
                }
                records[index].pop(key, None)
            else:
                success = float(score) >= threshold
                details[index][key] = {
                    "threshold": threshold,
                    "score": float(score),
                    "success": success,
                    "reason": reason or error or "",
                }
                records[index][key] = float(score)
            merged += 1
    return merged


def _index_by_name(records: list[dict[str, Any]], name: str | None) -> int | None:
    if name is None:
        return None
    for i, record in enumerate(records):
        if str(record.get("id")) == str(name):
            return i
    for i, record in enumerate(records):  # fallback: match by input text
        if str(record.get("input_query") or record.get("question")) == str(name):
            return i
    return None


def score_custom_metrics(
    records: list[dict[str, Any]],
    details: list[dict[str, Any]],
    latency_threshold_ms: float,
) -> None:
    """Latency + security + retrieval-keyword scores via the pure functions."""
    for i, record in enumerate(records):
        # Latency
        score, reason = cm.score_latency(record.get("latency_ms"), latency_threshold_ms)
        details[i]["latency_ms_check"] = {
            "threshold": THRESHOLDS["latency_ms_check"],
            "score": score,
            "success": score >= THRESHOLDS["latency_ms_check"],
            "reason": reason,
            "latency_threshold_ms": latency_threshold_ms,
        }
        record["latency_ms_check"] = score

        # Security: injection in the input, PII in the output
        score, reason = cm.score_prompt_injection(record.get("input_query"))
        details[i]["prompt_injection_input"] = {
            "threshold": THRESHOLDS["prompt_injection_input"],
            "score": score,
            "success": score >= THRESHOLDS["prompt_injection_input"],
            "reason": reason,
        }
        record["prompt_injection_input"] = score

        score, reason = cm.score_pii_leakage(record.get("actual_answer"))
        details[i]["pii_leakage_output"] = {
            "threshold": THRESHOLDS["pii_leakage_output"],
            "score": score,
            "success": score >= THRESHOLDS["pii_leakage_output"],
            "reason": reason,
        }
        record["pii_leakage_output"] = score

        # Dataset retrieval-keyword scorer (retrieval_only scoring_mode)
        kw_result = cm.score_retrieval_keywords(
            record.get("context"), record.get("expected_evidence_keywords")
        )
        details[i]["retrieval_keyword"] = {
            "threshold": THRESHOLDS["retrieval_keyword"],
            **kw_result,
        }
        record["retrieval_keyword"] = kw_result.get("score")
        if kw_result.get("score") is None and kw_result.get("applicable") is False:
            details[i]["retrieval_keyword"]["reason"] = (
                "negative control: no expected_evidence_keywords — excluded from scoring"
            )


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="eval_all_metrics_fast.py",
        description="Step 2: score results.jsonl with DeepEval -> evaluated_results.jsonl",
    )
    parser.add_argument("--results", type=Path, default=SCRIPT_DIR / "results.jsonl")
    parser.add_argument("--output", type=Path, default=SCRIPT_DIR / "evaluated_results.jsonl")
    parser.add_argument("--skip-llm-metrics", action="store_true",
                        help="run only the LLM-free metrics (latency, security, retrieval keywords)")
    parser.add_argument("--judge-model", default=None,
                        help="model for the LLM judges, e.g. 'gpt-4o-mini' (default: "
                             "deepeval's configured model; needs OPENAI_API_KEY)")
    parser.add_argument("--latency-threshold-ms", type=float, default=cm.DEFAULT_LATENCY_THRESHOLD_MS,
                        help="latency pass threshold in ms (default 20000)")
    parser.add_argument("--contextual-threshold", type=float, default=THRESHOLDS["contextual_relevancy"])
    parser.add_argument("--judge-threshold", type=float, default=0.7,
                        help="threshold for faithfulness / answer relevancy / correctness")
    args = parser.parse_args()

    if not args.results.is_file():
        sys.exit(f"✗ {args.results} not found — run eval_runner.py (Step 1) first.")

    records = load_jsonl(args.results)
    print(f"Step 2 — Scorer: {len(records)} result(s) from {args.results.name}")

    retrieval_only = bool(records) and all(
        not (r.get("actual_answer") or "").strip() for r in records
    )
    if retrieval_only:
        print("  mode: retrieval_only — generator metrics will be skipped (no answers generated)")

    thresholds = {
        **THRESHOLDS,
        "contextual_relevancy": args.contextual_threshold,
        "faithfulness": args.judge_threshold,
        "answer_relevancy": args.judge_threshold,
        "correctness": args.judge_threshold,
    }

    details: list[dict[str, Any]] = [{} for _ in records]

    # 1) LLM-free metrics (always available)
    score_custom_metrics(records, details, args.latency_threshold_ms)
    scored_keys = ["retrieval_keyword", "latency_ms_check", "prompt_injection_input", "pii_leakage_output"]

    # 2) DeepEval metrics
    test_cases, import_error = build_test_cases(records)
    llm_metrics: list[Any] = []
    if args.skip_llm_metrics:
        print("  LLM judge metrics skipped (--skip-llm-metrics)")
    elif import_error is not None:
        print(f"  ⚠ DeepEval not importable ({import_error}) — LLM judge metrics skipped")
    else:
        llm_metrics, skipped = build_llm_judge_metrics(
            args.judge_model, retrieval_only, thresholds
        )
        if skipped:
            print(f"  ⚠ skipped LLM metrics: {', '.join(skipped)}")
        if llm_metrics:
            print(f"  calling deepeval.evaluate() with {len(llm_metrics)} judge metric(s) "
                  f"on {len(test_cases)} test case(s)…")
            evaluation_output, evaluate_error = run_deepeval_evaluate(test_cases, llm_metrics)
            if evaluate_error:
                print(f"  ⚠ deepeval.evaluate failed: {evaluate_error} — judge scores omitted")
            else:
                merged = merge_deepeval_results(evaluation_output, records, details)
                print(f"  merged {merged} judge score(s) into the records")
                scored_keys += [k for k in LLM_JUDGE_KEYS if any(k in d for d in details)]

    # 3) merge details + write
    for i, record in enumerate(records):
        record["score_details"] = details[i]

    save_jsonl(args.output, records)
    print(f"\n✓ wrote {len(records)} scored record(s) to {args.output}")

    # quick scoreboard
    print("\n  quick scoreboard (avg score / passed / total):")
    for key in dict.fromkeys(scored_keys):  # dedupe, keep order
        scores = [d[key]["score"] for d in details if key in d and d[key]["score"] is not None]
        passed = sum(
            1
            for d in details
            if key in d
            and (
                d[key].get("success")
                if d[key].get("success") is not None
                else (d[key].get("score") is not None and d[key]["score"] >= 0.7)
            )
        )
        label = METRIC_CATALOG.get(key, (key, ""))[0]
        avg = sum(scores) / len(scores) if scores else float("nan")
        print(f"    {label:<38} {avg:5.2f}   {passed:>3}/{len(scores):<3}")

    print("\nnext: python evaluation_summary.py --results "
          f"{args.output.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
