from __future__ import annotations
from typing import Protocol
from .types import AgentResponse

class RagAgentProtocol(Protocol):
    async def ask(self, question: str) -> AgentResponse: ...
    def describe(self) -> dict[str, object]: ...


import time
from .types import AgentResponse, ChunkMetadata

class StubRagAgent:
    def __init__(self, top_k: int = 4, mode: str = "full", **kwargs: object) -> None:
        self.top_k = top_k
        self.mode = mode

    async def ask(self, question: str) -> AgentResponse:
        start = time.perf_counter()
        # ... mock logic ...
        return AgentResponse(
            input_query=question,
            actual_answer="Mock answer",
            context=["Mock chunk"],
            context_metadata=[ChunkMetadata(id="mock-1", score=0.9)],
            latency_ms=(time.perf_counter() - start) * 1000,
            latency_breakdown={"retrieval_ms": 10.0}
        )

    def describe(self) -> dict[str, object]:
        return {"agent": "StubRagAgent", "mode": self.mode}