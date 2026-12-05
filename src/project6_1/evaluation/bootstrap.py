"""Wire the real pipeline agent from the application's own settings.

``build_pipeline_agent`` constructs exactly the components production uses
(all built from ``.env``):

1. ``get_settings()`` / an explicit :class:`AppSettings` — QDRANT_URL,
   QDRANT_COLLECTION, EMBED_PROVIDER, LLM_PROVIDER, API keys, ...;
2. ``build_embed(settings)`` — the configured embedding provider, wrapped in
   ``CachedEmbed`` when ``EMBED_CACHE_ENABLED``;
3. ``build_vector_store(settings)`` — the configured Qdrant vector store
   holding the real ingested documents;
4. ``build_llm(settings)`` — the configured chat LLM (``VercelRouterLLM``,
   ``OpenRouterLLM``, ...) that writes grounded answers.

``LLM_PROVIDER=fake`` is rejected explicitly: evaluations must never
measure scripted answers.
"""

from __future__ import annotations

import logging

from ..core.config.settings import AppSettings, get_settings
from ..core.exceptions.base import ConfigError
from .agent import DEFAULT_SYSTEM_PROMPT, PipelineRagAgent

logger = logging.getLogger(__name__)

_FAKE_LLM_PROVIDER = "fake"


def build_pipeline_agent(
    settings: AppSettings | None = None,
    *,
    top_k: int = 5,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
) -> PipelineRagAgent:
    """Build the real pipeline agent from the application's own wiring.

    Reads the application settings (``.env``), constructs the configured
    embedder (``CachedEmbed``-wrapped), Qdrant vector store, optional
    reranker, and chat LLM, and returns a :class:`PipelineRagAgent` running
    against the real ingested data.

    Raises :class:`ConfigError` when ``LLM_PROVIDER`` is ``fake`` (evaluating
    scripted answers is meaningless) and lets provider construction errors
    (missing keys, unreachable Qdrant) propagate unchanged.
    """
    s = settings or get_settings()
    if s.llm_provider.value.lower() == _FAKE_LLM_PROVIDER:
        raise ConfigError(
            "LLM_PROVIDER=fake would evaluate scripted answers, not the real "
            "pipeline. Set a real provider (openrouter, vercel, openai, gemini, "
            "cohere) in .env before running the evaluation."
        )

    # Each factory builds the production adapter for the configured provider:
    # build_embed additionally wraps the provider in CachedEmbed.
    from ..domains.infrastructure.embed.factory import build_embed
    from ..domains.infrastructure.llm.factory import build_llm
    from ..domains.infrastructure.reranker.factory import build_reranker
    from ..domains.infrastructure.vector_store.factory import build_vector_store
    from ..domains.interfaces.reranker.base import BaseReranker

    reranker: BaseReranker | None = None
    try:
        reranker = build_reranker(s)
    except Exception as exc:
        logger.warning("Reranker unavailable; running dense-only retrieval: %s", exc)

    agent = PipelineRagAgent(
        embedder=build_embed(s),
        store=build_vector_store(s),
        llm=build_llm(s),
        reranker=reranker,
        top_k=top_k,
        fetch_k=s.hybrid_fetch_k,
        mode="dataset",
        system_prompt=system_prompt,
    )
    logger.info(
        "Real pipeline wired: llm=%s embed=%s store=%s reranker=%s collection=%s top_k=%d fetch_k=%d",
        s.llm_provider.value,
        s.embed_provider.value,
        s.vector_store_provider,
        type(reranker).__name__ if reranker is not None else "none",
        s.qdrant_collection_name,
        agent.top_k,
        agent.fetch_k,
    )
    return agent
