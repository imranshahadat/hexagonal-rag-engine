"""Core data types and dataset loading.

Two golden-dataset formats are supported and auto-detected:

- ``test_cases`` (retriever-focused): id, question, ground_truth, tier,
  test_type, expected_evidence_keywords. Used for retrieval-only scoring.
- ``eval_samples`` (generator-focused): id, question, ground_truth,
  contexts, question_type. Used for full (judge-based) scoring.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any, cast

from project6_1.evaluation.agent import AgentResponse, ChunkMetadata

logger = logging.getLogger(__name__)

__all__ = [
    "AgentResponse",
    "ChunkMetadata",
    "Dataset",
    "DatasetError",
    "EvalResult",
    "MetricCategory",
    "MetricStats",
    "ScoringMode",
    "TestCase",
    "load_dataset",
    "load_dataset_from_source",
]


class DatasetError(Exception):
    """Raised when a dataset file is missing, unreadable or malformed."""


class ScoringMode(StrEnum):
    FULL = "full"
    RETRIEVAL_ONLY = "retrieval_only"


class MetricCategory(StrEnum):
    RETRIEVER = "Retriever"
    GENERATOR = "Generator"
    LATENCY = "Latency"
    SECURITY = "Security"
    DATASET_RETRIEVER = "Retriever (dataset)"


# ``AgentResponse`` and ``ChunkMetadata`` are re-exported from the
# application source (``project6_1.evaluation.agent``) so the harness and
# the pytest suite share one class object for the agent under test.


@dataclass
class TestCase:
    id: str
    question: str
    expected_answer: str
    tier: str
    test_type: str
    expected_evidence_keywords: list[str]
    dataset_name: str = ""
    scoring_mode: ScoringMode = ScoringMode.FULL
    maps_to_advanced_question: str | None = None
    reference_contexts: list[str] = field(default_factory=list[str])


@dataclass
class EvalResult:
    case_id: str
    question: str
    tier: str
    test_type: str
    expected_answer: str
    agent_response: AgentResponse
    scores: dict[str, float]
    pass_fail: dict[str, bool]
    errors: dict[str, str] = field(default_factory=dict[str, str])
    metadata: dict[str, Any] = field(default_factory=dict[str, Any])


@dataclass
class MetricStats:
    category: MetricCategory
    display_name: str
    threshold: float
    total: int = 0
    passed: int = 0
    unscored_count: int = 0
    sum_score: float = 0.0

    @property
    def average_score(self) -> float | None:
        if self.total == 0:
            return None
        return round(self.sum_score / self.total, 4)

    @property
    def pass_rate(self) -> float | None:
        if self.total == 0:
            return None
        return round(self.passed / self.total, 4)


@dataclass
class Dataset:
    """A loaded dataset file with its resolved cases and scoring mode."""

    path: Path
    name: str
    scoring_mode: ScoringMode
    cases: list[TestCase]


def _require_str(item: dict[str, Any], key: str) -> str:
    """Fetch a mandatory string field from a raw JSON record."""
    value = item[key]
    if not isinstance(value, str):
        raise DatasetError(f"Field {key!r} must be a string, got {type(value).__name__}")
    return value


def _parse_scoring_mode(value: object) -> ScoringMode:
    return ScoringMode.RETRIEVAL_ONLY if "retrieval_only" in str(value) else ScoringMode.FULL


def _load_test_cases(
    payload: dict[str, Any], dataset_name: str, scoring_mode: ScoringMode
) -> list[TestCase]:
    raw_cases = cast(list[dict[str, Any]], payload.get("test_cases", []))
    cases: list[TestCase] = []
    for item in raw_cases:
        raw_keywords = cast(list[str], item.get("expected_evidence_keywords", []))
        cases.append(
            TestCase(
                id=_require_str(item, "id"),
                question=_require_str(item, "question"),
                expected_answer=_require_str(item, "ground_truth"),
                tier=_require_str(item, "tier"),
                test_type=_require_str(item, "test_type"),
                expected_evidence_keywords=raw_keywords,
                dataset_name=dataset_name,
                scoring_mode=scoring_mode,
                maps_to_advanced_question=item.get("maps_to_advanced_question"),
            )
        )
    return cases


def _load_eval_samples(
    payload: dict[str, Any], dataset_name: str, scoring_mode: ScoringMode
) -> list[TestCase]:
    raw_samples = cast(list[dict[str, Any]], payload.get("eval_samples", []))
    cases: list[TestCase] = []
    for item in raw_samples:
        question_type = item.get("question_type", "unknown")
        cases.append(
            TestCase(
                id=_require_str(item, "id"),
                question=_require_str(item, "question"),
                expected_answer=_require_str(item, "ground_truth"),
                tier=str(question_type),
                test_type=str(question_type),
                expected_evidence_keywords=[],
                dataset_name=dataset_name,
                # Generator datasets default to full (judge-based) scoring.
                scoring_mode=scoring_mode,
                reference_contexts=cast(list[str], item.get("contexts", [])),
            )
        )
    return cases


def load_dataset(path: Path) -> Dataset:
    """Load a dataset file, auto-detecting its format."""
    try:
        with path.open("r", encoding="utf-8") as file:
            raw: Any = json.load(file)
    except OSError as exc:
        raise DatasetError(f"Cannot read dataset file {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise DatasetError(f"Dataset file {path} is not valid JSON: {exc}") from exc

    payload = cast(dict[str, Any], raw)
    dataset_name = str(payload.get("dataset_name", path.stem))
    scoring_mode = _parse_scoring_mode(payload.get("scoring_mode", ""))

    if "test_cases" in payload:
        cases = _load_test_cases(payload, dataset_name, scoring_mode)
    elif "eval_samples" in payload:
        cases = _load_eval_samples(payload, dataset_name, scoring_mode)
    else:
        raise DatasetError(
            f"Dataset file {path} has neither 'test_cases' nor 'eval_samples' "
            "at the top level; unknown format."
        )

    logger.info("Loaded %d cases from %s (mode=%s)", len(cases), path, scoring_mode.value)
    return Dataset(path=path, name=dataset_name, scoring_mode=scoring_mode, cases=cases)


def load_dataset_from_source(path: Path) -> list[TestCase]:
    """Backwards-compatible loader returning only the test cases."""
    return load_dataset(path).cases
