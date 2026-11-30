"""Factory for creating embedding provider instances based on application settings."""

from __future__ import annotations

from collections.abc import Callable

from ....core.config.settings import AppSettings, get_settings
from ....core.exceptions.llm import LLMProviderError
from ...interfaces.embed.base import BaseEmbed
from .builder import build_provider_adapter
from .cohere_embed import CohereEmbeddingModel
from .gemini_embed import GeminiEmbeddingModel
from .openrouter_embed import OpenRouterEmbeddingModel
from .vercel_embed import VercelEmbeddingModel

# Provider name -> adapter class. Keys MUST cover every literal in
# the embedding provider enum so the config can never ask for a provider we
# can't build.
EMBED_REGISTRY: dict[str, Callable[[AppSettings], BaseEmbed]] = {
    "gemini": GeminiEmbeddingModel,
    "vercel": VercelEmbeddingModel,
    "cohere": CohereEmbeddingModel,
    "openrouter": OpenRouterEmbeddingModel,
}

# Provider name -> dotted path into AppSettings for the required API key.
# Providers that need NO key are absent from this map.
EMBED_API_KEY_REQUIREMENTS: dict[str, str] = {
    "gemini": "gemini_api_key",
    "vercel": "vercel_api_key",
    "cohere": "cohere_api_key",
    "openrouter": "openrouter_api_key",
}


def build_embed(settings: AppSettings | None = None) -> BaseEmbed:
    """Create and return the configured embedding provider instance.

    Validates up front that the configured provider actually exists in
    :data:`EMBED_REGISTRY` — the LLM provider enum also contains chat-only
    providers (``fake``, ``openai``) that cannot embed, so the check
    produces a precise error instead of a generic "unknown provider".
    """
    s = settings or get_settings()
    provider = s.embed_provider.value.lower()

    if provider not in EMBED_REGISTRY:
        raise LLMProviderError(
            f"embed provider {provider!r} is not registered; "
            f"supported embedding providers: {sorted(EMBED_REGISTRY)}. "
            f"Set EMBED_PROVIDER to one of these in .env "
            f"(note: not every LLM_PROVIDER value supports embeddings)."
        )

    embed = build_provider_adapter(
        provider_registry=EMBED_REGISTRY,
        provider_name=provider,
        provider_kind="embedding",
        api_key_setting_path=EMBED_API_KEY_REQUIREMENTS.get(provider),
        unknown_provider_error=LLMProviderError,
        application_settings=s,
    )

    # Cache repeated texts in-process so identical strings are never
    # re-embedded (index + query of the same chunk is a common pattern).
    if s.embed_cache_enabled:
        from .cached_embed import CachedEmbed

        return CachedEmbed(embed, max_entries=s.embed_cache_size)
    return embed


def available_embed_providers() -> tuple[str, ...]:
    """Return a tuple of all registered embedding provider names."""
    return tuple(EMBED_REGISTRY.keys())
