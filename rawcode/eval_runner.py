#!/usr/bin/env python3
"""Step 1 — The Runner: run the RAG pipeline against every question and
save the raw outputs to results.jsonl.

Running logic is deliberately separate from scoring logic (see
eval_all_metrics_fast.py): you can re-score the same run as many times as
you like without calling the pipeline or the LLM again.

For each dataset question the runner calls the agent's ``ask(question)``
function, which must return a dictionary containing:

    actual_answer   final text response
    context         list of retrieved documents (for Retriever eval)
    latency_ms      total wall-clock time in ms (for Latency eval)
    input_query     the original question (for Security eval)

Each results.jsonl line = one dataset record (question, expected_answer,
tier, ...) merged with the agent's dictionary plus a ``run_config`` block,
so every record is self-contained.

Usage:
    python eval_runner.py --agent stub_agent.StubRagAgent --mode full
    python eval_runner.py --agent rag_agent.RagAgent \
        --repo-root /path/to/llm_fabric_errors --mode retrieval --top-k 4
"""

from __future__ import annotations

import argparse
import asyncio
import importlib
import inspect
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))


def load_dataset(path: Path) -> list[dict[str, Any]]:
    """Read eval_dataset.jsonl; every line needs question + expected_answer."""
    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                sys.exit(f"✗ {path}:{line_no} is not valid JSON: {exc}")
            if "question" not in record:
                sys.exit(f"✗ {path}:{line_no} has no 'question' key")
            records.append(record)
    if not records:
        sys.exit(f"✗ {path} contains no test cases")
    return records


def build_agent(spec: str, kwargs: dict[str, Any]) -> Any:
    """Import 'module.Class' (from this script's directory) and construct it."""
    try:
        module_name, class_name = spec.rsplit(".", 1)
    except ValueError:
        sys.exit(f"✗ --agent must look like 'module.Class', got {spec!r}")
    try:
        module = importlib.import_module(module_name)
        agent_cls = getattr(module, class_name)
    except (ImportError, AttributeError) as exc:
        sys.exit(f"✗ cannot load agent {spec!r}: {exc}")

    # Only forward kwargs the agent's __init__ actually accepts, so both the
    # repo-wired RagAgent and lightweight stubs work with the same CLI.
    accepted = set(inspect.signature(agent_cls.__init__).parameters) - {"self"}
    dropped = {k: v for k, v in kwargs.items() if k not in accepted}
    if dropped:
        print(f"  (agent {class_name} ignores options: {', '.join(sorted(dropped))})")
    return agent_cls(**{k: v for k, v in kwargs.items() if k in accepted})


async def run(agent: Any, records: list[dict[str, Any]], output: Path,
              experiment_name: str) -> list[dict[str, Any]]:
    """Execute every question sequentially and stream results to output."""
    try:
        run_info = agent.describe()
    except Exception:
        run_info = {"agent": type(agent).__name__}

    run_config = {
        "experiment_name": experiment_name,
        "dataset": records[0].get("dataset_name", ""),
        "agent_spec": f"{type(agent).__module__}.{type(agent).__name__}",
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **run_info,
    }
    print(f"  agent config: {json.dumps(run_config, ensure_ascii=False)}\n")

    written = 0
    latencies: list[float] = []
    errors = 0
    with output.open("w", encoding="utf-8") as fh:
        for i, record in enumerate(records, 1):
            question = record["question"]
            t0 = time.perf_counter()
            try:
                agent_result = await agent.ask(question)
            except Exception as exc:  # agent crashed without returning a dict
                agent_result = {
                    "input_query": question,
                    "actual_answer": "",
                    "context": [],
                    "context_metadata": [],
                    "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
                    "latency_breakdown": {},
                    "error": f"{type(exc).__name__}: {exc}",
                }

            result = {**record, **agent_result, "run_config": run_config}
            fh.write(json.dumps(result, ensure_ascii=False) + "\n")
            fh.flush()
            written += 1

            status = "OK"
            if agent_result.get("error"):
                status = f"ERROR: {agent_result['error']}"
                errors += 1
            latencies.append(float(agent_result.get("latency_ms") or 0.0))
            preview = (agent_result.get("actual_answer") or "").replace("\n", " ")[:80]
            print(f"  [{i}/{len(records)}] {record.get('id', '?'):>4} "
                  f"{status}  latency={agent_result.get('latency_ms')}ms  {preview!r}")

    print(f"\n✓ wrote {written} results to {output}")
    if latencies:
        print(f"  latency: avg={sum(latencies) / len(latencies):.1f}ms  "
              f"min={min(latencies):.1f}ms  max={max(latencies):.1f}ms")
    if errors:
        print(f"  ⚠ {errors} question(s) ended with an error (see the 'error' field)")
    return records


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="eval_runner.py",
        description="Step 1: run the RAG pipeline over the eval dataset -> results.jsonl",
    )
    parser.add_argument("--dataset", type=Path, default=SCRIPT_DIR / "eval_dataset.jsonl",
                        help="JSONL dataset (default: eval_dataset.jsonl)")
    parser.add_argument("--output", type=Path, default=SCRIPT_DIR / "results.jsonl",
                        help="raw results file (default: results.jsonl)")
    parser.add_argument("--agent", default="rag_agent.RagAgent",
                        help="agent spec 'module.Class' (default: rag_agent.RagAgent; "
                             "use stub_agent.StubRagAgent for an offline smoke test)")
    parser.add_argument("--mode", choices=("full", "retrieval"), default="full",
                        help="full = retrieve + generate; retrieval = retrieve only, "
                             "skip the LLM (matches the dataset's retrieval_only scoring)")
    parser.add_argument("--top-k", type=int, default=4,
                        help="chunks passed to the LLM after reranking (default 4)")
    parser.add_argument("--fetch-k", type=int, default=20,
                        help="chunks fetched from the vector store before reranking (default 20)")
    parser.add_argument("--repo-root", default=None,
                        help="path to the llm_fabric_errors repo (for rag_agent.RagAgent)")
    parser.add_argument("--use-cache", action="store_true",
                        help="enable the semantic cache during the eval (default off)")
    parser.add_argument("--experiment-name", default="RAG_v1_k3",
                        help="name recorded in run_config (default: RAG_v1_k3)")
    parser.add_argument("--limit", type=int, default=None,
                        help="only run the first N questions (debugging)")
    args = parser.parse_args()

    if not args.dataset.is_file():
        sys.exit(
            f"✗ dataset {args.dataset} not found. Run 'python make_dataset.py' first "
            f"to build eval_dataset.jsonl from eval_dataset_source.json."
        )

    records = load_dataset(args.dataset)
    if args.limit:
        records = records[: args.limit]
    print(f"Step 1 — Runner: {len(records)} question(s) | agent={args.agent} | mode={args.mode}")

    kwargs = {
        "repo_root": args.repo_root,
        "top_k": args.top_k,
        "fetch_k": args.fetch_k,
        "mode": args.mode,
        "use_cache": args.use_cache,
    }
    agent = build_agent(args.agent, kwargs)

    output_dir = args.output.resolve().parent
    output_dir.mkdir(parents=True, exist_ok=True)
    asyncio.run(run(agent, records, args.output, args.experiment_name))
    return 0


if __name__ == "__main__":
    sys.exit(main())
