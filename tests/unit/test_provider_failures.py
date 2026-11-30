"""Failure-path tests: unknown providers, missing keys, auth errors, redaction.

Covers the error scenarios of the provider factories (issues: no
validation before instantiation, misleading exception types, sensitive
data in logs) plus the new embedding cache layer.
"""

from __future__ import annotations

import pytest

from project6_1.core.config.settings import AppSettings, LLMProviderEnum
from project6_1.core.exceptions.base import APIKeyMissingError, ConfigError
from project6_1.core.exceptions.llm import LLMAuthError, LLMError, LLMProviderError
from project6_1.core.exceptions.vector_store import VectorStoreProviderError
from project6_1.domains.infrastructure.embed.cached_embed import CachedEmbed
from project6_1.domains.infrastructure.embed.factory import build_embed
from project6_1.domains.infrastructure.llm.builder import build_provider
from project6_1.domains.infrastructure.llm.factory import LLM_REGISTRY, build_llm
from project6_1.domains.infrastructure.vector_store.factory import build_vector_store
from project6_1.domains.interfaces.embed.base import BaseEmbed, EmbedRequest


def make_settings(**overrides: object) -> AppSettings:
    """Settings with no .env loading so tests are hermetic."""
    return AppSettings(_env_file=None, **overrides)  # type: ignore[call-arg]


# ---- LLM factory -------------------------------------------------------------


def test_llm_registry_covers_every_enum_value() -> None:
    """Every provider in LLMProviderEnum must be buildable."""
    enum_values = {provider.value for provider in LLMProviderEnum}
    assert enum_values == set(LLM_REGISTRY), (
        f"registry {sorted(LLM_REGISTRY)} does not cover enum {sorted(enum_values)}"
    )


def test_unknown_llm_provider_raises_llm_provider_error() -> None:
    with pytest.raises(LLMProviderError, match="unknown LLM provider"):
        build_provider(
            registry=LLM_REGISTRY,
            provider="does-not-exist",
            kind="LLM",
            api_key_path=None,
            error=LLMProviderError,
            settings=None,
        )


def test_unknown_provider_via_env_fails_settings_validation() -> None:
    """A bogus LLM_PROVIDER value is rejected by pydantic before the factory."""
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        AppSettings(_env_file=None, llm_provider="does-not-exist")  # type: ignore[call-arg]


def test_llm_without_api_key_raises_api_key_missing() -> None:
    settings = make_settings(llm_provider=LLMProviderEnum.OPENAI, openai_api_key=None)
    with pytest.raises(APIKeyMissingError, match="openai"):
        build_llm(settings)


async def test_fake_llm_needs_no_key_and_echoes() -> None:
    settings = make_settings(llm_provider=LLMProviderEnum.FAKE)
    llm = build_llm(settings)
    reply = await llm.generate([{"role": "user", "content": "hello"}])
    assert "hello" in reply


# ---- embed factory ------------------------------------------------------------


def test_chat_only_provider_rejected_for_embeddings() -> None:
    """'fake' is a valid LLM provider but has no embed adapter."""
    settings = make_settings(embed_provider=LLMProviderEnum.FAKE)
    with pytest.raises(LLMProviderError, match="not registered"):
        build_embed(settings)


def test_embed_without_api_key_raises_api_key_missing() -> None:
    settings = make_settings(embed_provider=LLMProviderEnum.OPENROUTER, openrouter_api_key=None)
    with pytest.raises(APIKeyMissingError, match="openrouter"):
        build_embed(settings)


# ---- vector store factory ------------------------------------------------------


def test_unknown_vector_store_provider_raises_vector_store_error() -> None:
    """Vector store failures must not raise an LLM-flavoured exception."""
    settings = make_settings(vector_store_provider="pinecone-unknown")
    with pytest.raises(VectorStoreProviderError, match="vector store"):
        build_vector_store(settings)


def test_vector_store_provider_error_is_not_llm_error() -> None:
    settings = make_settings(vector_store_provider="nope")
    with pytest.raises(VectorStoreProviderError) as exc_info:
        build_vector_store(settings)
    assert not isinstance(exc_info.value, LLMError)


# ---- LLM error mapping ---------------------------------------------------------


def test_auth_error_mapping_from_raw_provider_exception() -> None:
    mapped = LLMError.from_provider_error(
        RuntimeError("Error code: 401 - invalid api key"),
        provider="openai",
    )
    assert isinstance(mapped, LLMAuthError)
    assert mapped.provider == "openai"


# ---- production profile validator ------------------------------------------------


def test_production_env_with_localhost_urls_is_rejected() -> None:
    with pytest.raises(ConfigError, match="APP_ENV"):
        make_settings(app_env="prod")  # default QDRANT_URL/REDIS_URL are localhost


def test_production_env_with_real_urls_is_accepted() -> None:
    settings = make_settings(
        app_env="prod",
        qdrant_url="https://qdrant.example.com:6333",
        redis_url="rediss://default:pass@cache.example.com:6379/0",
    )
    assert settings.app_env == "prod"


def test_dev_env_allows_localhost_defaults() -> None:
    settings = make_settings(app_env="dev")
    assert settings.qdrant_url.startswith("http://localhost")


# ---- embedding cache layer -------------------------------------------------------


class CountingEmbed(BaseEmbed):
    """Fake embed that records every real provider call."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    async def generate_embedding(self, request: EmbedRequest) -> list[float]:
        self.calls.append(request["text"])
        return [float(len(request["text"])), 1.0]


async def test_cached_embed_skips_repeated_text() -> None:
    inner = CountingEmbed()
    cached = CachedEmbed(inner, max_entries=8)

    first = await cached.generate_embedding({"text": "same text"})
    second = await cached.generate_embedding({"text": "same text"})
    await cached.generate_embedding({"text": "other text"})

    assert first == second
    assert inner.calls == ["same text", "other text"]  # only one embed per text
    assert cached.stats()["hits"] == 1
    assert cached.stats()["misses"] == 2


async def test_cached_embed_evicts_least_recently_used() -> None:
    inner = CountingEmbed()
    cached = CachedEmbed(inner, max_entries=2)

    await cached.generate_embedding({"text": "a"})
    await cached.generate_embedding({"text": "b"})
    await cached.generate_embedding({"text": "c"})  # evicts "a"
    await cached.generate_embedding({"text": "a"})  # miss -> re-embed

    assert inner.calls.count("a") == 2
    assert cached.stats()["entries"] == 2


# ---- log redaction ---------------------------------------------------------------


def test_sensitive_keys_are_redacted() -> None:
    from project6_1.core.logging.setup import redact_sensitive

    event = redact_sensitive(
        None,
        "info",
        {"api_key": "sk-or-v1-abcdef123456", "provider": "openai"},
    )
    assert event["api_key"] == "[REDACTED]"
    assert event["provider"] == "openai"


def test_secret_shaped_values_in_messages_are_redacted() -> None:
    from project6_1.core.logging.setup import redact_sensitive

    event = redact_sensitive(
        None,
        "info",
        {"error": "401 for key sk-or-v1-abcdef1234567890"},
    )
    assert "sk-or-v1" not in event["error"]
    assert "[REDACTED]" in event["error"]


# ---- health checks ----------------------------------------------------------------


async def test_startup_health_checks_report_every_component() -> None:
    from project6_1.core.dependency.providers import run_startup_health_checks

    settings = make_settings(cache_enabled=False, llm_provider=LLMProviderEnum.FAKE)
    statuses = await run_startup_health_checks(settings)

    assert set(statuses) == {"llm", "embed", "vector_store", "semantic_cache"}
    # The fake LLM needs no key, so it reports ok; Qdrant isn't running
    # here, so it degrades to a failed status instead of raising.
    assert statuses["llm"] == "ok"
    assert statuses["semantic_cache"] == "disabled"
    assert "failed" in statuses["vector_store"]
