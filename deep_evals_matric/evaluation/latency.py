"""Latency scoring: wall-clock milliseconds per case, lower is better.

The purest stage: no agent, no judge, no I/O — it only reads
``response.latency_ms`` and applies the threshold rule (pass when
``latency_ms <= threshold``, because for latency a lower value is better).
Runs for every case regardless of scoring mode, exactly as before the
stage split.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from ..types import AgentResponse, TestCase
from .base import LATENCY_KEY, MetricRunResult, passes_threshold

__all__ = ["LatencyStage"]

logger = logging.getLogger(__name__)


@dataclass
class LatencyStage:
    """Wall-clock latency measurement (needs no judge, never disabled)."""

    name: str = "latency"
    uses_judge: bool = False
    judge_ready: bool = True

    async def run(self, case: TestCase, response: AgentResponse) -> MetricRunResult:
        result = MetricRunResult()
        result.scores[LATENCY_KEY] = response.latency_ms
        result.pass_fail[LATENCY_KEY] = passes_threshold(LATENCY_KEY, response.latency_ms)
        return result

    def preflight(self) -> None:
        """Nothing to preflight: latency measurement needs no judge."""
