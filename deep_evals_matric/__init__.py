"""DeepEval-based RAG evaluation harness (production grade).

Pipeline: load golden datasets -> run the RAG agent -> score responses
(built-in DeepEval metrics + GEval guardrails, LLM judge pluggable: OpenAI,
OpenRouter, Vercel AI Gateway or any OpenAI-compatible endpoint) -> save one
JSON results file per dataset -> save the combined ``final_results.json`` ->
append the run to the cumulative ``history.json`` (run #1, #2, #3, ...).

Entry points:

- ``python -m deep_evals_matric.cli`` — full CLI (multiple datasets, judge
  provider/model selection, concurrency, retries, output location).
- ``python -m deep_evals_matric.run_eval`` — quick run over the golden datasets.
"""

from __future__ import annotations

from .agents import RagAgentProtocol, StubRagAgent
from .config import (
    DEFAULT_THRESHOLD,
    HARNESS_VERSION,
    METRIC_THRESHOLDS,
    EvalConfigError,
    JudgeConfig,
    JudgeProvider,
)
from .evaluator import Evaluator
from .geval import (
    make_correctness_geval,
    make_pii_leakage_geval,
    make_prompt_injection_geval,
)
from .judge import MockJudge, create_judge
from .metrics import (
    MetricRunResult,
    aggregate_results,
    build_judge_metric_factories,
    calculate_deepeval_metrics,
)
from .pipeline import PipelineOptions, PipelineResult, run_evaluation
from .reporter import print_file_summary, print_final_summary, print_history_note
from .results import (
    FINAL_RESULTS_FILENAME,
    HISTORY_FILENAME,
    CaseRecord,
    FileRecord,
    FinalRecord,
    HistoryDatasetEntry,
    HistoryRunEntry,
    HistorySyncResult,
    MetricRecord,
    ResultsError,
    append_run_history,
    build_case_record,
    build_history_entry,
    build_metric_records,
    sync_run_history,
)
from .types import (
    AgentResponse,
    Dataset,
    DatasetError,
    EvalResult,
    ScoringMode,
    TestCase,
    load_dataset,
    load_dataset_from_source,
)

__version__ = HARNESS_VERSION

__all__ = [
    "DEFAULT_THRESHOLD",
    "FINAL_RESULTS_FILENAME",
    "HARNESS_VERSION",
    "HISTORY_FILENAME",
    "METRIC_THRESHOLDS",
    "AgentResponse",
    "CaseRecord",
    "Dataset",
    "DatasetError",
    "EvalConfigError",
    "EvalResult",
    "Evaluator",
    "FileRecord",
    "FinalRecord",
    "HistoryDatasetEntry",
    "HistoryRunEntry",
    "HistorySyncResult",
    "JudgeConfig",
    "JudgeProvider",
    "MetricRecord",
    "MetricRunResult",
    "MockJudge",
    "PipelineOptions",
    "PipelineResult",
    "RagAgentProtocol",
    "ResultsError",
    "ScoringMode",
    "StubRagAgent",
    "TestCase",
    "aggregate_results",
    "append_run_history",
    "build_case_record",
    "build_history_entry",
    "build_judge_metric_factories",
    "build_metric_records",
    "calculate_deepeval_metrics",
    "create_judge",
    "load_dataset",
    "load_dataset_from_source",
    "make_correctness_geval",
    "make_pii_leakage_geval",
    "make_prompt_injection_geval",
    "print_file_summary",
    "print_final_summary",
    "print_history_note",
    "run_evaluation",
    "sync_run_history",
]
