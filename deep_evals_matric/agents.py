"""RAG agent protocol and re-exports of the real pipeline adapter.

The agent under test, :class:`PipelineRagAgent`, lives in the application
source (``src/project6_1/evaluation/agent.py``) so the evaluation suite
imports the *actual* pipeline class from ``src/...``. This module keeps the
harness's public API stable: ``from deep_evals_matric.agents import
PipelineRagAgent`` still works — it is the same class object.

``RagAgentProtocol`` is the structural contract for custom agents (``ask`` +
``describe``): swap in a thinner or heavier variant (reranking, caching, ...)
and pass it to ``Evaluator`` / ``run_evaluation``.

``skip_generation`` lets retrieval-only evaluations skip the LLM call: the
agent still embeds the question and retrieves real chunks, but does not
spend time or tokens generating an answer that will not be scored.
"""

from __future__ import annotations

from typing import Protocol

from project6_1.evaluation.agent import (
    DEFAULT_SYSTEM_PROMPT,
    AgentResponse,
    ChunkMetadata,
    PipelineRagAgent,
)

__all__ = [
    "DEFAULT_SYSTEM_PROMPT",
    "AgentResponse",
    "ChunkMetadata",
    "PipelineRagAgent",
    "RagAgentProtocol",
]


class RagAgentProtocol(Protocol):
    """Anything that can answer questions and describe itself."""

    async def ask(self, question: str, *, skip_generation: bool = False) -> AgentResponse: ...

    def describe(self) -> dict[str, object]: ...
