"""End-to-end orchestration shared by the CLI entry points.

For every dataset file this runs the agent, evaluates the responses, saves
that file's own JSON results, and finally writes the combined
``final_results.json`` for the whole run.

Judge-provider resilience knobs travel on :class:`PipelineOptions`
(backoff, judge rate limiting, circuit breaker, stage selection) and are
handed to the stage-based :class:`~deep_evals_matric.evaluation.runner.Evaluator`;
see :mod:`~deep_evals_matric.evaluation.resilience` for how they stop the
429/503 death spiral.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

import deepeval
from deepeval.models import DeepEvalBaseLLM

from .agents import RagAgentProtocol
from .config import HARNESS_VERSION
from .evaluation.resilience import RateLimiter, RetryPolicy
from .evaluator import Evaluator
from .metrics import aggregate_results
from .results import (
    FINAL_RESULTS_FILENAME,
    HISTORY_FILENAME,
    FileRecord,
    FileSummary,
    FinalRecord,
    HistoryRunEntry,
    ResultsError,
    append_run_history,
    build_case_record,
    build_metric_records,
    new_run_dir,
    save_file_record,
    save_final_record,
)
from .types import Dataset, DatasetError, EvalResult, ScoringMode, TestCase, load_dataset

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PipelineOptions:
    """Tunable knobs for one evaluation run."""

    results_dir: Path = Path("results")
    mode_override: ScoringMode | None = None  # None = respect each dataset
    max_concurrency: int = 4
    max_retries: int = 2
    include_case_details: bool = True
    # Judge resilience (see evaluation/resilience.py):
    backoff_base: float = 1.0  # first retry delay; doubles each attempt
    backoff_max: float = 20.0  # ceiling for one backoff wait
    circuit_breaker_threshold: int = 3  # consecutive all-fail cases -> skip judge (0 = never)
    judge_min_interval: float = 0.0  # seconds between judge metric starts (RPM cap)
    judge_max_in_flight: int = 0  # concurrent judge measurements (0 = unbounded)
    stage_names: tuple[str, ...] | None = None  # None = all stages


@dataclass
class PipelineResult:
    """Everything produced by one run."""

    final: FinalRecord
    run_dir: Path
    file_records: list[FileRecord]
    final_path: Path
    history_entry: HistoryRunEntry | None = None
    history_path: Path | None = None


async def run_evaluation(
    dataset_paths: Sequence[Path],
    agent: RagAgentProtocol,
    judge: DeepEvalBaseLLM | None,
    *,
    options: PipelineOptions | None = None,
) -> PipelineResult:
    """Evaluate every dataset file and persist per-file + final results."""
    opts = options if options is not None else PipelineOptions()
    started = _utc_now()
    run_dir = new_run_dir(opts.results_dir)
    judge_name = _judge_model_name(judge)
    logger.info(
        "Starting evaluation run: %d dataset(s), judge=%s, stages=%s",
        len(dataset_paths),
        judge_name or "none (judge metrics skipped)",
        " ".join(opts.stage_names) if opts.stage_names else "all",
    )

    policy = RetryPolicy(
        max_retries=opts.max_retries,
        base_delay=opts.backoff_base,
        max_delay=opts.backoff_max,
        circuit_breaker_threshold=opts.circuit_breaker_threshold,
    )
    limiter = RateLimiter(
        min_interval=opts.judge_min_interval, max_in_flight=opts.judge_max_in_flight
    )
    evaluator = Evaluator(
        agent,
        judge,
        max_concurrency=opts.max_concurrency,
        max_retries=opts.max_retries,
        policy=policy,
        rate_limiter=limiter,
        stage_names=opts.stage_names,
    )

    file_records: list[FileRecord] = []
    saved_paths: dict[str, Path] = {}
    all_results: list[EvalResult] = []

    for dataset_path in dataset_paths:
        record, results = await _evaluate_one(dataset_path, agent, judge, evaluator, opts)
        file_records.append(record)
        all_results.extend(results)

        saved = save_file_record(run_dir, record)
        saved_paths[record.source_file] = saved
        logger.info("Saved %s (%d cases)", saved, len(results) if record.load_error is None else 0)

    finished = _utc_now()
    final = _build_final_record(
        run_id=run_dir.name,
        started=started,
        finished=finished,
        opts=opts,
        agent=agent,
        judge=judge,
        file_records=file_records,
        saved_paths=saved_paths,
        all_results=all_results,
    )
    final_path = save_final_record(run_dir, final)
    logger.info("Final results saved to %s", final_path)

    history_entry = _record_history(opts, final, file_records, saved_paths)
    history_path = opts.results_dir / HISTORY_FILENAME if history_entry is not None else None

    return PipelineResult(
        final=final,
        run_dir=run_dir,
        file_records=file_records,
        final_path=final_path,
        history_entry=history_entry,
        history_path=history_path,
    )


def _record_history(
    opts: PipelineOptions,
    final: FinalRecord,
    file_records: list[FileRecord],
    saved_paths: dict[str, Path],
) -> HistoryRunEntry | None:
    """Append this run to the cumulative history; never fails the run."""
    try:
        return append_run_history(
            opts.results_dir,
            final=final,
            file_records=file_records,
            saved_paths=saved_paths,
        )
    except ResultsError as exc:
        logger.error("Could not update run history: %s", exc)
        return None


async def _evaluate_one(
    dataset_path: Path,
    agent: RagAgentProtocol,
    judge: DeepEvalBaseLLM | None,
    evaluator: Evaluator,
    opts: PipelineOptions,
) -> tuple[FileRecord, list[EvalResult]]:
    """Load and evaluate one dataset file; never raises on bad input."""
    agent_info = agent.describe()
    judge_name = _judge_model_name(judge)
    started = _utc_now()

    try:
        dataset = load_dataset(dataset_path)
    except DatasetError as exc:
        logger.error("Skipping dataset %s: %s", dataset_path, exc)
        record = FileRecord(
            source_file=str(dataset_path),
            dataset_name=dataset_path.stem,
            scoring_mode="unknown",
            status="load_error",
            agent=agent_info,
            judge_model=judge_name,
            started_at=_iso(started),
            finished_at=_iso(started),
            duration_seconds=0.0,
            total_cases=0,
            load_error=str(exc),
        )
        return record, []

    cases = _apply_mode_override(dataset, opts.mode_override)
    effective_mode = opts.mode_override or dataset.scoring_mode
    logger.info(
        "Evaluating %d cases from %s (mode=%s)",
        len(cases),
        dataset_path,
        effective_mode.value,
    )

    results = await evaluator.run_batch(cases)
    stats = aggregate_results(results)
    finished = _utc_now()

    record = FileRecord(
        source_file=str(dataset_path),
        dataset_name=dataset.name,
        scoring_mode=effective_mode.value,
        status="ok",
        agent=agent_info,
        judge_model=judge_name,
        started_at=_iso(started),
        finished_at=_iso(finished),
        duration_seconds=(finished - started).total_seconds(),
        total_cases=len(results),
        summary=build_metric_records(stats),
        cases=[
            build_case_record(result, include_details=opts.include_case_details)
            for result in results
        ],
    )
    return record, results


def _apply_mode_override(dataset: Dataset, override: ScoringMode | None) -> list[TestCase]:
    """Return the dataset's cases with the CLI scoring-mode override applied."""
    if override is None:
        return list(dataset.cases)
    return [replace(case, scoring_mode=override) for case in dataset.cases]


def _build_final_record(
    *,
    run_id: str,
    started: datetime,
    finished: datetime,
    opts: PipelineOptions,
    agent: RagAgentProtocol,
    judge: DeepEvalBaseLLM | None,
    file_records: list[FileRecord],
    saved_paths: dict[str, Path],
    all_results: list[EvalResult],
) -> FinalRecord:
    overall_stats = aggregate_results(all_results)
    mode_label = opts.mode_override.value if opts.mode_override is not None else "dataset"
    return FinalRecord(
        run_id=run_id,
        started_at=_iso(started),
        finished_at=_iso(finished),
        duration_seconds=(finished - started).total_seconds(),
        mode=mode_label,
        agent=agent.describe(),
        judge_model=_judge_model_name(judge),
        harness_version=HARNESS_VERSION,
        deepeval_version=str(getattr(deepeval, "__version__", "unknown")),
        total_cases=len(all_results),
        datasets=[
            FileSummary(
                source_file=record.source_file,
                dataset_name=record.dataset_name,
                status=record.status,
                results_file=saved_paths.get(record.source_file, Path(FINAL_RESULTS_FILENAME)).name,
                total_cases=record.total_cases,
            )
            for record in file_records
        ],
        overall=build_metric_records(overall_stats),
    )


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _judge_model_name(judge: DeepEvalBaseLLM | None) -> str | None:
    """Judge model name (``get_model_name`` is ``*args``-typed in deepeval)."""
    if judge is None:
        return None
    # getattr keeps pyright strict happy: direct access would be "partially
    # unknown" because DeepEvalBaseLLM.get_model_name uses *args, **kwargs.
    get_name = cast("Callable[[], str]", getattr(judge, "get_model_name"))  # noqa: B009
    return get_name()


def _iso(value: datetime) -> str:
    return value.isoformat(timespec="seconds")
