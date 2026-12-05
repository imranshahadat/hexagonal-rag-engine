"""Command-line entry point for the RAG evaluation framework.

Run from the repository root::

    python -m deep_evals_matric.cli --dataset golden_dataset/ --judge openrouter

The agent under evaluation is always the real pipeline (``PipelineRagAgent``):
the configured embedding provider, the configured Qdrant vector store with
the ingested documents, and the configured chat LLM. Exit codes: 0 =
success, 1 = no data / all datasets failed, 2 = configuration error.

Rate-limit / 503 knobs (see ``deep_evals_matric.evaluation.resilience``):
``--backoff-base``/``--backoff-max`` shape the exponential retry backoff,
``--judge-min-interval`` caps judge calls per minute, and the circuit
breaker (--circuit-breaker) skips judge metrics after repeated provider
failure instead of retrying into a dead endpoint for every case.

Stage selection (``--stages retrieval,latency``) runs a slice of the
evaluation in isolation — retrieval and latency need no judge LLM, so they
can be regression-tested without provider quota.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from pathlib import Path

from .agents import RagAgentProtocol
from .bootstrap import build_default_agent
from .config import EvalConfigError, JudgeConfig
from .evaluation.runner import STAGE_NAMES
from .judge import create_judge
from .pipeline import PipelineOptions, run_evaluation
from .reporter import print_file_summary, print_final_summary, print_history_note
from .results import sync_run_history
from .types import ScoringMode

logger = logging.getLogger(__name__)

_JUDGE_CHOICES = ("auto", "cent", "openrouter", "vercel")
_MODE_CHOICES = {"dataset": None, "full": ScoringMode.FULL, "retrieval": ScoringMode.RETRIEVAL_ONLY}


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="RAG Evaluation Framework (DeepEval + GEval)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--dataset",
        action="append",
        type=Path,
        default=None,
        metavar="PATH",
        help="Dataset file or directory of *.json files; repeatable",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Chunks retrieved from the vector store per question",
    )
    parser.add_argument(
        "--judge",
        choices=list(_JUDGE_CHOICES),
        default="auto",
        help="LLM judge provider (auto = first configured key in the environment)",
    )
    parser.add_argument("--judge-model", default=None, help="Override the judge model name")
    parser.add_argument(
        "--mode",
        choices=list(_MODE_CHOICES),
        default="dataset",
        help="Scoring mode: 'dataset' respects each dataset's own mode",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results"),
        help="Output directory",
    )
    parser.add_argument(
        "--sync-history",
        action="store_true",
        help="Rebuild <results-dir>/history.json from existing run directories "
        "(no evaluation, no API calls), then exit",
    )
    parser.add_argument(
        "--concurrency", type=int, default=4, help="Max cases evaluated in parallel"
    )
    parser.add_argument(
        "--retries", type=int, default=3, help="Attempts per judge metric measurement"
    )
    parser.add_argument(
        "--backoff-base",
        type=float,
        default=1.0,
        help="First retry delay in seconds; doubles on every attempt (429/5xx only)",
    )
    parser.add_argument(
        "--backoff-max",
        type=float,
        default=20.0,
        help="Ceiling for a single backoff wait in seconds",
    )
    parser.add_argument(
        "--judge-min-interval",
        type=float,
        default=0.0,
        help="Minimum seconds between judge metric starts (RPM cap, 60/interval)",
    )
    parser.add_argument(
        "--judge-max-in-flight",
        type=int,
        default=0,
        help="Max concurrent judge measurements (0 = bounded by --concurrency only)",
    )
    parser.add_argument(
        "--circuit-breaker",
        type=int,
        default=3,
        help="Disable judge metrics after N consecutive cases with no judge "
        "scores (0 = keep retrying for every case)",
    )
    parser.add_argument(
        "--stages",
        type=str,
        default=None,
        metavar="LIST",
        help="Comma-separated stage subset/order to run: " + ",".join(STAGE_NAMES)
        + " (default: all). retrieval+latency need no judge",
    )
    parser.add_argument(
        "--no-case-details",
        action="store_true",
        help="Blank out questions/answers/context in result files (keeps scores)",
    )
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging")
    return parser


def _parse_stages(raw: str | None) -> tuple[str, ...] | None:
    """Parse the ``--stages`` list; None = run every stage."""
    if raw is None:
        return None
    names = tuple(name.strip().lower() for name in raw.split(",") if name.strip())
    if not names:
        raise EvalConfigError("--stages is empty; valid stages: " + ", ".join(STAGE_NAMES))
    unknown = [name for name in names if name not in STAGE_NAMES]
    if unknown:
        raise EvalConfigError(
            f"Unknown stage(s) {unknown}; valid stages: {', '.join(STAGE_NAMES)}."
        )
    return names


def _expand_datasets(values: list[Path] | None) -> list[Path]:
    """Expand CLI dataset args (files or directories) into a deduplicated list."""
    paths: list[Path] = []
    for value in values if values else [Path("golden_dataset")]:
        if value.is_dir():
            paths.extend(sorted(value.glob("*.json")))
        else:
            paths.append(value)

    unique: list[Path] = []
    for path in paths:
        if path not in unique:
            unique.append(path)
    return unique


def _build_agent(top_k: int, mode: str) -> RagAgentProtocol:
    """Wire the real application pipeline (embed -> Qdrant -> LLM)."""
    return build_default_agent(top_k=top_k, mode=mode)


async def _run(args: argparse.Namespace) -> int:
    if args.sync_history:
        sync = sync_run_history(args.results_dir)
        print(
            f"History rebuilt: {sync.total_runs} run(s) recorded in {sync.path} "
            f"({sync.imported_runs} recovered from run directories)"
        )
        if sync.skipped:
            logger.warning("Unreadable run directories skipped: %s", ", ".join(sync.skipped))
            return 1
        return 0

    try:
        stage_names = _parse_stages(args.stages)
    except EvalConfigError as exc:
        logger.error("Stage selection error: %s", exc)
        return 2

    datasets = _expand_datasets(args.dataset)
    if not datasets:
        logger.error("No dataset files found.")
        return 1
    for dataset in datasets:
        if not dataset.exists():
            logger.error("Dataset not found: %s", dataset)
            return 1

    try:
        judge_config = JudgeConfig.from_env(provider=args.judge, model_override=args.judge_model)
    except EvalConfigError as exc:
        logger.error("Judge configuration error: %s", exc)
        return 2
    judge = create_judge(judge_config) if judge_config is not None else None

    try:
        agent = _build_agent(args.top_k, args.mode)
    except EvalConfigError as exc:
        logger.error("Agent pipeline configuration error: %s", exc)
        return 2

    options = PipelineOptions(
        results_dir=args.results_dir,
        mode_override=_MODE_CHOICES[args.mode],
        max_concurrency=args.concurrency,
        max_retries=args.retries,
        include_case_details=not args.no_case_details,
        backoff_base=args.backoff_base,
        backoff_max=args.backoff_max,
        circuit_breaker_threshold=args.circuit_breaker,
        judge_min_interval=args.judge_min_interval,
        judge_max_in_flight=args.judge_max_in_flight,
        stage_names=stage_names,
    )

    pipeline = await run_evaluation(datasets, agent, judge, options=options)

    for record in pipeline.file_records:
        print_file_summary(record)
    print_final_summary(pipeline.final)
    if pipeline.history_path is not None and pipeline.history_entry is not None:
        print_history_note(pipeline.history_path, pipeline.history_entry.run_index)

    failed = sum(1 for record in pipeline.file_records if record.load_error is not None)
    if failed == len(pipeline.file_records):
        logger.error("All %d datasets failed to load.", failed)
        return 1
    if failed:
        logger.warning("%d of %d datasets failed to load.", failed, len(pipeline.file_records))
    return 0


def main() -> None:
    """CLI entry point."""
    args = _build_parser().parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    )
    sys.exit(asyncio.run(_run(args)))


if __name__ == "__main__":
    main()
