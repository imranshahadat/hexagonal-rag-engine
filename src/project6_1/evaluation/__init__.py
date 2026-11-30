"""The real RAG pipeline agent, part of the application source.

``PipelineRagAgent`` runs the production flow end to end for one question:
embed it with the configured embedding provider (``CachedEmbed``-wrapped),
retrieve real chunks from the configured vector store (Qdrant), and generate
a grounded answer with the configured chat LLM (e.g. ``VercelRouterLLM``).

The evaluation harness (``deep_evals_matric``) and the pytest DeepEval suite
(``tests/deepeval``) both import this class as the agent under test, so every
measurement reflects the true deployed pipeline — the same components the app
builds from ``.env`` — instead of mock documents or DeepEval-generated text.
"""

from __future__ import annotations

from .agent import (
    DEFAULT_SYSTEM_PROMPT,
    AgentResponse,
    ChunkMetadata,
    PipelineRagAgent,
)
from .bootstrap import build_pipeline_agent

__all__ = [
    "DEFAULT_SYSTEM_PROMPT",
    "AgentResponse",
    "ChunkMetadata",
    "PipelineRagAgent",
    "build_pipeline_agent",
]
