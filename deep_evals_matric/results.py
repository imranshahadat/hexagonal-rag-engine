"""Result persistence: per-dataset JSON records and the combined final results.

Every run writes to its own timestamped directory, and every run is appended
to a single cumulative history file::

    results/
        history.json                             <- EVERY run ever, in order
        run_20261130_073012/
            Golden_Retriver_results.json        <- per-dataset results
            afghanistan_caac_s_2026_728_eval_results.json
            final_results.json                   <- combined final results
        run_20261130_084557/
            ...

``history.json`` accumulates the 1st result, 2nd result, 3rd result, ... of
this results directory (``run_index`` 1, 2, 3, ...) so runs can be compared
over time, while each run directory keeps the full per-case detail.

All writes are atomic (temp file + ``os.replace``), so a crash never leaves
a half-written results file behind.
"""

from __future__ import annotations

import json
import logging
import os
import time
from collections.abc import Generator, Iterable, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, fields, is_dataclass
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path
from typing import Final, cast

from .types import AgentResponse, EvalResult, MetricStats

logger = logging.getLogger(__name__)

#: Filename for the combined final results of a run.
FINAL_RESULTS_FILENAME = "final_results.json"

#: Filename of the cumulative run history (auto-appended after every run).
HISTORY_FILENAME = "history.json"

#: Schema version written into the history file header.
HISTORY_SCHEMA_VERSION: Final[int] = 1

#: Seconds to wait for the history lock before appending without it.
HISTORY_LOCK_TIMEOUT: Final[float] = 10.0

#: A history lock older than this is considered abandoned and gets removed.
HISTORY_LOCK_STALE_AFTER: Final[float] = 30.0


class ResultsError(Exception):
    """Raised when result files cannot be written."""


@dataclass
class MetricRecord:
    """Aggregated statistics for one metric key, as persisted to JSON."""

    key: str
    category: str
    display_name: str
    threshold: float
    average_score: float | None
    pass_rate: float | None
    total: int
    passed: int
    unscored: int


@dataclass
class CaseRecord:
    """One evaluated test case, as persisted to JSON.

    With ``include_details=False`` the sensitive text fields (question,
    expected/actual answer, retrieved context) are blanked, keeping only the
    measurements — useful when results leave a trusted environment.
    """

    case_id: str
    tier: str
    test_type: str
    question: str
    expected_answer: str
    actual_answer: str
    latency_ms: float
    context: list[str]
    scores: dict[str, float]
    pass_fail: dict[str, bool]
    errors: dict[str, str]


@dataclass
class FileRecord:
    """Results of one dataset file (its own JSON artifact)."""

    source_file: str
    dataset_name: str
    scoring_mode: str
    status: str  # "ok" | "load_error"
    agent: dict[str, object]
    judge_model: str | None
    started_at: str
    finished_at: str
    duration_seconds: float
    total_cases: int
    summary: dict[str, MetricRecord] = field(default_factory=dict[str, MetricRecord])
    cases: list[CaseRecord] = field(default_factory=list[CaseRecord])
    load_error: str | None = None


@dataclass
class FileSummary:
    """Per-dataset entry inside the final results file."""

    source_file: str
    dataset_name: str
    status: str
    results_file: str
    total_cases: int


@dataclass
class FinalRecord:
    """Combined final results across every dataset of the run."""

    run_id: str
    started_at: str
    finished_at: str
    duration_seconds: float
    mode: str
    agent: dict[str, object]
    judge_model: str | None
    harness_version: str
    deepeval_version: str
    total_cases: int
    datasets: list[FileSummary] = field(default_factory=list[FileSummary])
    overall: dict[str, MetricRecord] = field(default_factory=dict[str, MetricRecord])


@dataclass
class HistoryDatasetEntry:
    """Per-dataset snapshot inside one history run entry."""

    dataset_name: str
    source_file: str
    status: str
    total_cases: int
    results_file: str
    summary: dict[str, MetricRecord] = field(default_factory=dict[str, MetricRecord])


@dataclass
class HistoryRunEntry:
    """One run's entry in the cumulative ``history.json``.

    Every run appends exactly one entry (``run_index`` 1, 2, 3, ... in
    execution order), so the file reads as: first result, second result,
    third result, ... Each entry is self-contained (per-dataset and overall
    metric statistics) and points at the run's full result files via
    ``run_id``/``results_file``.
    """

    run_index: int
    run_id: str
    started_at: str
    finished_at: str
    duration_seconds: float
    mode: str
    agent_name: str
    judge_model: str | None
    harness_version: str
    deepeval_version: str
    total_cases: int
    datasets: list[HistoryDatasetEntry] = field(default_factory=list[HistoryDatasetEntry])
    overall: dict[str, MetricRecord] = field(default_factory=dict[str, MetricRecord])


@dataclass
class HistorySyncResult:
    """Outcome of rebuilding the run history from saved artifacts."""

    path: Path
    total_runs: int
    imported_runs: int
    skipped: list[str] = field(default_factory=list[str])


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _iso(value: datetime) -> str:
    return value.isoformat(timespec="seconds")


def build_metric_records(stats: dict[str, MetricStats]) -> dict[str, MetricRecord]:
    """Convert aggregated statistics into their persisted form."""
    return {
        key: MetricRecord(
            key=key,
            category=stat.category.value,
            display_name=stat.display_name,
            threshold=stat.threshold,
            average_score=stat.average_score,
            pass_rate=stat.pass_rate,
            total=stat.total,
            passed=stat.passed,
            unscored=stat.unscored_count,
        )
        for key, stat in sorted(stats.items())
    }


def build_case_record(result: EvalResult, *, include_details: bool = True) -> CaseRecord:
    """Convert one evaluation result into its persisted form."""
    response: AgentResponse = result.agent_response
    return CaseRecord(
        case_id=result.case_id,
        tier=result.tier,
        test_type=result.test_type,
        question=result.question if include_details else "",
        expected_answer=result.expected_answer if include_details else "",
        actual_answer=response.actual_answer if include_details else "",
        latency_ms=response.latency_ms,
        context=list(response.context) if include_details else [],
        scores=dict(result.scores),
        pass_fail=dict(result.pass_fail),
        errors=dict(result.errors),
    )


def _to_jsonable(value: object) -> object:
    """Recursively convert dataclasses, enums, paths and containers to JSON."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Enum):
        return value.value
    if is_dataclass(value) and not isinstance(value, type):
        return {f.name: _to_jsonable(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, dict):
        as_dict = cast("dict[object, object]", value)
        return {str(key): _to_jsonable(item) for key, item in as_dict.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        as_seq = cast("Iterable[object]", value)
        return [_to_jsonable(item) for item in as_seq]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, datetime):
        return _iso(value)
    return str(value)


def write_json_atomic(path: Path, payload: object) -> None:
    """Serialize ``payload`` to ``path`` atomically (temp file + replace)."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(_to_jsonable(payload), indent=2, ensure_ascii=False)
        tmp_path = path.with_name(path.name + ".tmp")
        tmp_path.write_text(text, encoding="utf-8")
        os.replace(tmp_path, path)
    except OSError as exc:
        raise ResultsError(f"Cannot write results file {path}: {exc}") from exc


def new_run_dir(results_dir: Path) -> Path:
    """Create and return a fresh, timestamped run directory."""
    timestamp = _utc_now().strftime("%Y%m%d_%H%M%S")
    run_dir = results_dir / f"run_{timestamp}"
    suffix = 1
    while run_dir.exists():
        suffix += 1
        run_dir = results_dir / f"run_{timestamp}_{suffix}"
    run_dir.mkdir(parents=True)
    logger.info("Run directory: %s", run_dir)
    return run_dir


def save_file_record(run_dir: Path, record: FileRecord) -> Path:
    """Save one dataset's record as ``<stem>_results.json`` inside the run dir."""
    stem = Path(record.source_file).stem or "dataset"
    path = run_dir / f"{stem}_results.json"
    suffix = 2
    while path.exists():
        path = run_dir / f"{stem}_results_{suffix}.json"
        suffix += 1
    write_json_atomic(path, record)
    return path


def save_final_record(run_dir: Path, record: FinalRecord) -> Path:
    """Save the combined final results inside the run directory."""
    path = run_dir / FINAL_RESULTS_FILENAME
    write_json_atomic(path, record)
    return path


def build_history_entry(
    final: FinalRecord,
    file_records: Sequence[FileRecord],
    saved_paths: Mapping[str, Path],
    run_index: int,
) -> HistoryRunEntry:
    """Build one run's entry for the cumulative history file."""
    datasets: list[HistoryDatasetEntry] = []
    for record in file_records:
        results_file = saved_paths.get(record.source_file)
        datasets.append(
            HistoryDatasetEntry(
                dataset_name=record.dataset_name,
                source_file=record.source_file,
                status=record.status,
                total_cases=record.total_cases,
                results_file=results_file.name if results_file is not None else "",
                summary=dict(record.summary),
            )
        )
    return HistoryRunEntry(
        run_index=run_index,
        run_id=final.run_id,
        started_at=final.started_at,
        finished_at=final.finished_at,
        duration_seconds=final.duration_seconds,
        mode=final.mode,
        agent_name=_agent_label(final.agent),
        judge_model=final.judge_model,
        harness_version=final.harness_version,
        deepeval_version=final.deepeval_version,
        total_cases=final.total_cases,
        datasets=datasets,
        overall=dict(final.overall),
    )


def append_run_history(
    results_dir: Path,
    final: FinalRecord,
    file_records: Sequence[FileRecord],
    saved_paths: Mapping[str, Path],
) -> HistoryRunEntry:
    """Append one run to the cumulative ``history.json`` of ``results_dir``.

    Existing entries are kept verbatim (forward compatible with older
    schema versions); the whole file is rewritten atomically. The new entry
    gets ``run_index`` = number of recorded runs + 1, i.e. 1, 2, 3, ... in
    execution order. Returns the appended entry.

    Raises :class:`ResultsError` only if the file cannot be written — a
    history problem must never fail an evaluation run.
    """
    results_dir.mkdir(parents=True, exist_ok=True)
    path = results_dir / HISTORY_FILENAME
    with _history_lock(results_dir):
        runs = _read_history_runs(path)
        entry = build_history_entry(
            final, file_records, saved_paths, run_index=len(runs) + 1
        )
        payload: dict[str, object] = {
            "schema_version": HISTORY_SCHEMA_VERSION,
            "total_runs": len(runs) + 1,
            "last_updated": _iso(_utc_now()),
            "runs": [*runs, entry],
        }
        write_json_atomic(path, payload)
    logger.info("Run #%d appended to history: %s", entry.run_index, path)
    return entry


def sync_run_history(results_dir: Path) -> HistorySyncResult:
    """Rebuild the cumulative history from the ``run_*`` directories on disk.

    Every ``run_*/final_results.json`` becomes one history entry (its
    per-dataset metric summaries reloaded from the per-dataset results
    files), entries are sorted chronologically and renumbered 1..N — so runs
    that happened before ``history.json`` existed become the first entries.
    Recorded entries whose run directory no longer exists are preserved.
    No agent is run and no judge is contacted; this only reads saved
    artifacts.
    """
    results_dir.mkdir(parents=True, exist_ok=True)
    path = results_dir / HISTORY_FILENAME
    with _history_lock(results_dir):
        existing = _read_history_runs(path)
        existing_ids = {
            run_id for raw in existing if (run_id := _run_id_of(raw)) is not None
        }
        entries: list[HistoryRunEntry] = []
        skipped: list[str] = []
        for run_dir in _iter_run_dirs(results_dir):
            entry = _parse_run_dir(run_dir)
            if entry is None:
                skipped.append(run_dir.name)
            else:
                entries.append(entry)
        parsed_ids = {entry.run_id for entry in entries}
        for raw in existing:
            run_id = _run_id_of(raw)
            if run_id is not None and run_id not in parsed_ids:
                orphan = _parse_history_entry(raw)
                if orphan is not None:
                    entries.append(orphan)
        entries.sort(key=lambda entry: (entry.started_at, entry.run_id))
        for index, entry in enumerate(entries, start=1):
            entry.run_index = index
        payload: dict[str, object] = {
            "schema_version": HISTORY_SCHEMA_VERSION,
            "total_runs": len(entries),
            "last_updated": _iso(_utc_now()),
            "runs": entries,
        }
        write_json_atomic(path, payload)
    imported = sum(1 for entry in entries if entry.run_id not in existing_ids)
    logger.info(
        "History rebuilt from run directories: %d run(s), %d recovered, %d unreadable",
        len(entries),
        imported,
        len(skipped),
    )
    return HistorySyncResult(
        path=path, total_runs=len(entries), imported_runs=imported, skipped=skipped
    )


@contextmanager
def _history_lock(results_dir: Path) -> Generator[None, None, None]:
    """Best-effort exclusive lock around the history read-modify-write.

    Uses a lock file created with ``O_CREAT | O_EXCL`` (portable). If the lock
    cannot be acquired within :data:`HISTORY_LOCK_TIMEOUT` seconds, the
    append proceeds without it (logged) — the atomic replace still prevents
    half-written files. Locks older than :data:`HISTORY_LOCK_STALE_AFTER`
    seconds are considered abandoned and removed.
    """
    lock_path = results_dir / (HISTORY_FILENAME + ".lock")
    deadline = time.monotonic() + HISTORY_LOCK_TIMEOUT
    acquired = False
    while time.monotonic() < deadline and not acquired:
        try:
            fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            if _lock_is_stale(lock_path):
                _discard_lock(lock_path)  # abandoned by a crashed process
            time.sleep(0.05)
        except OSError as exc:
            logger.warning("History lock unavailable (%s); appending without it.", exc)
            break
        else:
            os.close(fd)
            acquired = True
    if not acquired:
        logger.warning(
            "History lock busy for %.0fs; appending without it.", HISTORY_LOCK_TIMEOUT
        )
    try:
        yield
    finally:
        if acquired:
            _discard_lock(lock_path)


def _lock_is_stale(lock_path: Path) -> bool:
    """True if the lock file is older than the stale threshold."""
    try:
        age = time.time() - lock_path.stat().st_mtime
    except OSError:
        return False
    return age > HISTORY_LOCK_STALE_AFTER


def _discard_lock(lock_path: Path) -> None:
    """Remove the lock file, ignoring races with other processes."""
    try:
        lock_path.unlink(missing_ok=True)
    except OSError:
        logger.debug("Could not remove history lock %s", lock_path)


def _iter_run_dirs(results_dir: Path) -> list[Path]:
    """All ``run_*`` directories under ``results_dir``, oldest name first."""
    return sorted(path for path in results_dir.glob("run_*") if path.is_dir())


def _run_id_of(raw: object) -> str | None:
    """Extract ``run_id`` from a stored history entry, if present."""
    if not isinstance(raw, dict):
        return None
    value = cast("dict[object, object]", raw).get("run_id")
    return value if isinstance(value, str) else None


def _parse_run_dir(run_dir: Path) -> HistoryRunEntry | None:
    """Rebuild one history entry from a run directory's saved artifacts."""
    final_path = run_dir / FINAL_RESULTS_FILENAME
    try:
        raw: object = json.loads(final_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        logger.warning("Skipping %s (unreadable: %s)", final_path, exc)
        return None
    if not isinstance(raw, dict):
        logger.warning("Skipping %s (not a JSON object)", final_path)
        return None
    record = cast("dict[object, object]", raw)
    run_id = _get_str(record, "run_id")
    started = _get_str(record, "started_at")
    finished = _get_str(record, "finished_at")
    mode = _get_str(record, "mode")
    if run_id is None or started is None or finished is None or mode is None:
        logger.warning("Skipping %s (missing core fields)", final_path)
        return None
    agent = record.get("agent")
    return HistoryRunEntry(
        run_index=0,  # renumbered by the caller
        run_id=run_id,
        started_at=started,
        finished_at=finished,
        duration_seconds=_get_number(record, "duration_seconds") or 0.0,
        mode=mode,
        agent_name=_agent_label(agent),
        judge_model=_get_str(record, "judge_model"),
        harness_version=_get_str(record, "harness_version") or "unknown",
        deepeval_version=_get_str(record, "deepeval_version") or "unknown",
        total_cases=_get_int(record, "total_cases") or 0,
        datasets=_parse_final_datasets(run_dir, record.get("datasets")),
        overall=_parse_metric_records(record.get("overall")),
    )


def _parse_final_datasets(run_dir: Path, raw_datasets: object) -> list[HistoryDatasetEntry]:
    """Dataset summaries from a final record, loading per-file summaries."""
    if not isinstance(raw_datasets, list):
        return []
    items = cast("list[object]", raw_datasets)
    entries: list[HistoryDatasetEntry] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        record = cast("dict[object, object]", item)
        dataset_name = _get_str(record, "dataset_name")
        if dataset_name is None:
            continue
        results_file = _get_str(record, "results_file")
        entries.append(
            HistoryDatasetEntry(
                dataset_name=dataset_name,
                source_file=_get_str(record, "source_file") or "",
                status=_get_str(record, "status") or "unknown",
                total_cases=_get_int(record, "total_cases") or 0,
                results_file=results_file or "",
                summary=_load_metric_summary(run_dir, results_file),
            )
        )
    return entries


def _load_metric_summary(run_dir: Path, results_file: str | None) -> dict[str, MetricRecord]:
    """Load the metric summary from a per-dataset results file, if readable."""
    if not results_file:
        return {}
    path = run_dir / results_file
    try:
        raw: object = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        logger.warning("No metric summary from %s (%s)", path, exc)
        return {}
    if not isinstance(raw, dict):
        return {}
    return _parse_metric_records(cast("dict[object, object]", raw).get("summary"))


def _parse_history_entry(raw: object) -> HistoryRunEntry | None:
    """Reparse a stored history entry (for entries without a run directory)."""
    if not isinstance(raw, dict):
        return None
    record = cast("dict[object, object]", raw)
    run_id = _get_str(record, "run_id")
    started = _get_str(record, "started_at")
    finished = _get_str(record, "finished_at")
    mode = _get_str(record, "mode")
    if run_id is None or started is None or finished is None or mode is None:
        return None
    return HistoryRunEntry(
        run_index=_get_int(record, "run_index") or 0,
        run_id=run_id,
        started_at=started,
        finished_at=finished,
        duration_seconds=_get_number(record, "duration_seconds") or 0.0,
        mode=mode,
        agent_name=_get_str(record, "agent_name") or "unknown-agent",
        judge_model=_get_str(record, "judge_model"),
        harness_version=_get_str(record, "harness_version") or "unknown",
        deepeval_version=_get_str(record, "deepeval_version") or "unknown",
        total_cases=_get_int(record, "total_cases") or 0,
        datasets=_parse_history_datasets(record.get("datasets")),
        overall=_parse_metric_records(record.get("overall")),
    )


def _parse_history_datasets(raw: object) -> list[HistoryDatasetEntry]:
    """Dataset summaries from a stored history entry (summaries inline)."""
    if not isinstance(raw, list):
        return []
    items = cast("list[object]", raw)
    entries: list[HistoryDatasetEntry] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        record = cast("dict[object, object]", item)
        dataset_name = _get_str(record, "dataset_name")
        if dataset_name is None:
            continue
        entries.append(
            HistoryDatasetEntry(
                dataset_name=dataset_name,
                source_file=_get_str(record, "source_file") or "",
                status=_get_str(record, "status") or "unknown",
                total_cases=_get_int(record, "total_cases") or 0,
                results_file=_get_str(record, "results_file") or "",
                summary=_parse_metric_records(record.get("summary")),
            )
        )
    return entries


def _parse_metric_records(raw: object) -> dict[str, MetricRecord]:
    """Parse a ``summary``/``overall`` mapping of metric records."""
    if not isinstance(raw, dict):
        return {}
    as_dict = cast("dict[object, object]", raw)
    records: dict[str, MetricRecord] = {}
    for key, value in as_dict.items():
        if not isinstance(key, str):
            continue
        record = _parse_metric_record(value)
        if record is not None:
            records[key] = record
    return records


def _parse_metric_record(raw: object) -> MetricRecord | None:
    """Parse one metric record mapping; None when fields are missing/wrong."""
    if not isinstance(raw, dict):
        return None
    record = cast("dict[object, object]", raw)
    key = _get_str(record, "key")
    category = _get_str(record, "category")
    display_name = _get_str(record, "display_name")
    threshold = _get_number(record, "threshold")
    total = _get_int(record, "total")
    passed = _get_int(record, "passed")
    unscored = _get_int(record, "unscored")
    if (
        key is None
        or category is None
        or display_name is None
        or threshold is None
        or total is None
        or passed is None
        or unscored is None
    ):
        logger.debug("Skipping malformed metric record %r", key)
        return None
    return MetricRecord(
        key=key,
        category=category,
        display_name=display_name,
        threshold=threshold,
        average_score=_get_number(record, "average_score"),
        pass_rate=_get_number(record, "pass_rate"),
        total=total,
        passed=passed,
        unscored=unscored,
    )


def _get_str(raw: Mapping[object, object], key: str) -> str | None:
    """Read a string field from parsed JSON."""
    value = raw.get(key)
    return value if isinstance(value, str) else None


def _get_number(raw: Mapping[object, object], key: str) -> float | None:
    """Read a numeric field from parsed JSON (booleans rejected)."""
    value = raw.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _get_int(raw: Mapping[object, object], key: str) -> int | None:
    """Read an integer field from parsed JSON (booleans rejected)."""
    value = raw.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _read_history_runs(path: Path) -> list[object]:
    """Read the existing ``runs`` list; back up and reset an unreadable file."""
    if not path.exists():
        return []
    try:
        raw: object = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        _backup_history(path, str(exc))
        return []
    runs = _extract_runs(raw)
    if runs is None:
        _backup_history(path, "not a JSON object with a 'runs' list")
        return []
    return runs


def _extract_runs(raw: object) -> list[object] | None:
    """Extract the ``runs`` list from parsed history JSON, if well formed."""
    if not isinstance(raw, dict):
        return None
    as_dict = cast("dict[object, object]", raw)
    runs: object = as_dict.get("runs")
    if not isinstance(runs, list):
        return None
    return list(cast("list[object]", runs))


def _backup_history(path: Path, reason: str) -> None:
    """Move an unreadable history file aside instead of destroying it."""
    stamp = _utc_now().strftime("%Y%m%d_%H%M%S")
    backup = path.with_name(f"{path.stem}_corrupt_{stamp}{path.suffix}")
    try:
        os.replace(path, backup)
    except OSError as exc:
        logger.error("History file unreadable (%s) and not backed up: %s", reason, exc)
    else:
        logger.error(
            "History file unreadable (%s); backed up to %s and restarted", reason, backup
        )


def _agent_label(agent: object) -> str:
    """Human-readable agent label, e.g. ``PipelineRagAgent (mode=full)``."""
    if not isinstance(agent, dict):
        return "unknown-agent"
    as_dict = cast("dict[object, object]", agent)
    name = as_dict.get("agent")
    mode = as_dict.get("mode")
    label = name if isinstance(name, str) and name else "unknown-agent"
    if isinstance(mode, str) and mode:
        return f"{label} (mode={mode})"
    return label
