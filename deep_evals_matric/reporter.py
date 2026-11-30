"""Console reporting for per-file and final results."""

from __future__ import annotations

from pathlib import Path

from .results import FileRecord, FinalRecord, MetricRecord

_LINE = "=" * 88
_ROW = "{:<28} {:>9} {:>8} {:>9} {:>14} {:>9}"


def print_file_summary(record: FileRecord) -> None:
    """Print the summary table for one dataset file."""
    print(_LINE)
    status = f" [{record.status}]" if record.status != "ok" else ""
    print(f"Dataset: {record.dataset_name}{status}")
    print(f"Source:  {record.source_file}")
    print(
        f"Mode: {record.scoring_mode} | Cases: {record.total_cases} "
        f"| Judge: {record.judge_model or 'none'} "
        f"| Duration: {record.duration_seconds:.2f}s"
    )
    if record.load_error:
        print(f"Load error: {record.load_error}")
        print(_LINE)
        return
    _print_table(record.summary)
    print(_LINE)


def print_final_summary(record: FinalRecord) -> None:
    """Print the combined summary across every dataset of the run."""
    print(_LINE)
    print(f"FINAL RESULTS - run {record.run_id}")
    print(
        f"Mode: {record.mode} | Cases: {record.total_cases} "
        f"| Judge: {record.judge_model or 'none'} "
        f"| Duration: {record.duration_seconds:.2f}s"
    )
    print(f"Datasets: {len(record.datasets)}")
    for dataset in record.datasets:
        print(
            f"  - {dataset.dataset_name} ({dataset.status}, {dataset.total_cases} cases)"
            f" -> {dataset.results_file}"
        )
    _print_table(record.overall)
    print(_LINE)


def _print_table(summary: dict[str, MetricRecord]) -> None:
    """Print the metric table (header + rows) for a summary."""
    print(_ROW.format("Metric", "Thr", "Avg", "Pass %", "Passed/Total", "Unscored"))
    print("-" * 88)
    for metric in summary.values():
        avg = f"{metric.average_score:.3f}" if metric.average_score is not None else "N/A"
        rate = f"{metric.pass_rate * 100:.1f}%" if metric.pass_rate is not None else "N/A"
        count = f"{metric.passed}/{metric.total}"
        print(
            _ROW.format(
                metric.display_name,
                f"{metric.threshold:g}",
                avg,
                rate,
                count,
                metric.unscored,
            )
        )


def print_history_note(path: Path, run_index: int) -> None:
    """Point at the cumulative history file after a run."""
    print(f"History: run #{run_index} appended to {path} (all runs kept, in order)")
