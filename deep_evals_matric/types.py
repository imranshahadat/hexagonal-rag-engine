from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Any
from enum import Enum

class ScoringMode(str, Enum):
    FULL = "full"
    RETRIEVAL_ONLY = "retrieval_only"

class MetricCategory(str, Enum):
    RETRIEVER = "Retriever"
    GENERATOR = "Generator"
    LATENCY = "Latency"
    SECURITY = "Security"
    DATASET_RETRIEVER = "Retriever (dataset)"

@dataclass(frozen=True)
class ChunkMetadata:
    id: Optional[str] = None
    score: Optional[float] = None
    source: Optional[str] = None
    page: Optional[int] = None
    kind: Optional[str] = None

@dataclass
class AgentResponse:
    input_query: str
    actual_answer: str
    context: list[str]
    context_metadata: list[ChunkMetadata]
    latency_ms: float
    latency_breakdown: dict[str, float]
    error: Optional[str] = None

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
    maps_to_advanced_question: Optional[str] = None

@dataclass
class EvalResult:
    case_id: str
    question: str
    tier: str
    agent_response: AgentResponse
    # Explicitly type these dicts to avoid 'Unknown' errors
    scores: dict[str, float] 
    pass_fail: dict[str, bool]
    metadata: dict[str, Any] = field(default_factory=dict)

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
    def average_score(self) -> Optional[float]:
        if self.total == 0: return None
        return round(self.sum_score / self.total, 4)

    @property
    def pass_rate(self) -> Optional[float]:
        if self.total == 0: return None
        return round(self.passed / self.total, 4)



# In types.py
import json
from pathlib import Path
from typing import List

def load_dataset_from_source(path: Path) -> List[TestCase]:
    """Converts the source JSON format into TestCase dataclasses."""
    with open(path, 'r') as f:
        data = json.load(f)
    
    cases = []
    for item in data.get('test_cases', []):
        cases.append(TestCase(
            id=item['id'],
            question=item['question'],
            expected_answer=item['ground_truth'],
            tier=item['tier'],
            test_type=item['test_type'],
            expected_evidence_keywords=item.get('expected_evidence_keywords', []),
            dataset_name=data.get('dataset_name', ''),
            scoring_mode=ScoringMode.RETRIEVAL_ONLY if "retrieval_only" in data.get('scoring_mode', '') else ScoringMode.FULL
        ))
    return cases