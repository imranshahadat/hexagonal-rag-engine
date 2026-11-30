"""RAG agent protocol and a deterministic stub implementation."""

from __future__ import annotations

import time
from typing import Protocol

from .types import AgentResponse, ChunkMetadata


class RagAgentProtocol(Protocol):
    """Anything that can answer questions and describe itself."""

    async def ask(self, question: str) -> AgentResponse: ...

    def describe(self) -> dict[str, object]: ...


class StubRagAgent:
    """Offline stand-in agent returning a fixed, deterministic response.

    Swap in your production agent by implementing ``RagAgentProtocol`` and
    passing it to :class:`~deep_evals_matric.evaluator.Evaluator`.
    """

    def __init__(self, top_k: int = 4, mode: str = "full") -> None:
        self.top_k = top_k
        self.mode = mode

    async def ask(self, question: str) -> AgentResponse:
        start = time.perf_counter()
        latency_ms = (time.perf_counter() - start) * 1000
        return AgentResponse(
            input_query=question,
            actual_answer="Mock answer",
            context=["Mock chunk"],
            context_metadata=[ChunkMetadata(id="mock-1", score=0.9)],
            latency_ms=latency_ms,
            latency_breakdown={"retrieval_ms": latency_ms},
        )

    def describe(self) -> dict[str, object]:
        return {"agent": "StubRagAgent", "mode": self.mode, "top_k": self.top_k}
