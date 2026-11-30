"""DeepEval-based RAG evaluation harness (production grade).

Pipeline: load golden datasets -> run the REAL RAG pipeline agent (embed
the question, retrieve real chunks from the configured Qdrant vector
store, generate the answer with the configured chat LLM) -> score the
responses (built-in DeepEval metrics + GEval guardrails, LLM judge:
OpenAI, OpenRouter, Vercel AI Gateway or any OpenAI-compatible endpoint)
-> save one JSON results file per dataset -> save the combined
``final_results.json`` -> append the run to the cumulative
``history.json`` (run #1, #2, #3, ...).

There is no stub or mock anywhere in this package: the evaluation always
measures the real pipeline and the real data stored in the vector store.

Entry points:

- ``python -m deep_evals_matric.cli`` — full CLI (multiple datasets, judge
  provider/model selection, top-k, concurrency, retries, output location).
- ``python -m deep_evals_matric.run_eval`` — quick run over the golden datasets.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

# The agent under test lives in the application source. Make ``project6_1``
# importable before any submodule import, even when the app package is not
# installed and the harness is run straight from the repository root.
_REPO_ROOT = _Path(__file__).resolve().parent.parent
try:
    import project6_1 as _app  # noqa: F401
except ImportError:  # not installed: fall back to the src/ tree
    if (_REPO_ROOT / "src" / "project6_1").is_dir() and str(_REPO_ROOT / "src") not in _sys.path:
        _sys.path.insert(0, str(_REPO_ROOT / "src"))

from .agents import PipelineRagAgent, RagAgentProtocol  # noqa: E402
from .bootstrap import build_default_agent  # noqa: E402
from .config import (  # noqa: E402
    DEFAULT_THRESHOLD,
    HARNESS_VERSION,
    METRIC_THRESHOLDS,
    EvalConfigError,
    JudgeConfig,
    JudgeProvider,
)
from .evaluator import Evaluator  # noqa: E402
from .geval import (  # noqa: E402
    make_correctness_geval,
    make_pii_leakage_geval,
    make_prompt_injection_geval,
)
from .judge import create_judge  # noqa: E402
from .metrics import (  # noqa: E402
    MetricRunResult,
    aggregate_results,
    build_judge_metric_factories,
    calculate_deepeval_metrics,
)
from .pipeline import PipelineOptions, PipelineResult, run_evaluation  # noqa: E402
from .reporter import (  # noqa: E402
    print_file_summary,
    print_final_summary,
    print_history_note,
)
from .results import (  # noqa: E402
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
from .types import (  # noqa: E402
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
    "PipelineOptions",
    "PipelineRagAgent",
    "PipelineResult",
    "RagAgentProtocol",
    "ResultsError",
    "ScoringMode",
    "TestCase",
    "aggregate_results",
    "append_run_history",
    "build_case_record",
    "build_default_agent",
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
