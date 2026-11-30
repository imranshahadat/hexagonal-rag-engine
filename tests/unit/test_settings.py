"""Test AppSettings configuration loading and validation.

Merged from the former duplicate ``ttest_settings.py`` (which pytest
could not auto-discover due to its name).
"""

from __future__ import annotations

import pytest
from pydantic import SecretStr, ValidationError

from project6_1.core.config.settings import (
    AppSettings,
    LLMProviderEnum,
    get_settings,
    reset_settings_cache,
)
from project6_1.core.dependency.providers import DEFAULT_BASE_URLS, DEFAULT_MODELS


class TestAppSettingsDefaults:
    """Test default values in AppSettings."""

    def test_default_embed_provider_is_vercel(self) -> None:
        """Default embed provider should be VERCEL (see EMBED_PROVIDER default)."""
        settings = AppSettings(_env_file=None)  # type: ignore[call-arg]
        assert settings.embed_provider == LLMProviderEnum.VERCEL

    def test_default_llm_provider_is_gemini(self) -> None:
        """Default LLM provider should be GEMINI."""
        settings = AppSettings(_env_file=None)  # type: ignore[call-arg]
        assert settings.llm_provider == LLMProviderEnum.GEMINI

    def test_default_gemini_embedding_model(self) -> None:
        """Default Gemini embedding model should be gemini-embedding-001."""
        settings = AppSettings(_env_file=None)  # type: ignore[call-arg]
        assert settings.gemini_embedding_model == "gemini-embedding-001"

    def test_default_llm_max_retries(self) -> None:
        """Default max retries should be 3."""
        settings = AppSettings(_env_file=None)  # type: ignore[call-arg]
        assert settings.llm_max_retries == 3

    def test_api_keys_are_none_by_default(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """API keys should be None when not set in environment."""
        for key in ("GEMINI_API_KEY", "OPENAI_API_KEY", "COHERE_API_KEY"):
            monkeypatch.delenv(key, raising=False)
        settings = AppSettings(_env_file=None)  # type: ignore[call-arg]
        assert settings.gemini_api_key is None
        assert settings.openai_api_key is None
        assert settings.cohere_api_key is None

    def test_default_ingest_batch_size(self) -> None:
        """Default ingestion batch size should be 16."""
        settings = AppSettings(_env_file=None)  # type: ignore[call-arg]
        assert settings.ingest_batch_size == 16

    def test_default_app_env_is_dev(self) -> None:
        """Default environment profile should be dev (localhost allowed)."""
        settings = AppSettings(_env_file=None)  # type: ignore[call-arg]
        assert settings.app_env == "dev"


class TestAppSettingsWithValues:
    """Test AppSettings with explicit values."""

    def test_can_set_gemini_api_key(self) -> None:
        """Should accept a string API key and wrap it in SecretStr."""
        settings = AppSettings(_env_file=None, gemini_api_key="test-key-123")  # type: ignore[call-arg]
        assert isinstance(settings.gemini_api_key, SecretStr)
        assert settings.gemini_api_key.get_secret_value() == "test-key-123"

    def test_can_override_embed_provider(self) -> None:
        """Should allow overriding the embed provider."""
        settings = AppSettings(_env_file=None, embed_provider=LLMProviderEnum.OPENAI)  # type: ignore[call-arg]
        assert settings.embed_provider == LLMProviderEnum.OPENAI

    def test_can_set_custom_gemini_model(self) -> None:
        """Should allow custom Gemini embedding model."""
        settings = AppSettings(_env_file=None, gemini_embedding_model="custom-model")  # type: ignore[call-arg]
        assert settings.gemini_embedding_model == "custom-model"


class TestLLMProviderEnum:
    """Test LLMProviderEnum values."""

    def test_all_providers_exist(self) -> None:
        """All expected providers should be in the enum."""
        assert hasattr(LLMProviderEnum, "GEMINI")
        assert hasattr(LLMProviderEnum, "OPENAI")
        assert hasattr(LLMProviderEnum, "OPENROUTER")
        assert hasattr(LLMProviderEnum, "COHERE")
        assert hasattr(LLMProviderEnum, "VERCEL")
        assert hasattr(LLMProviderEnum, "FAKE")

    def test_gemini_value(self) -> None:
        """GEMINI enum value should be lowercase 'gemini'."""
        assert LLMProviderEnum.GEMINI.value == "gemini"


class TestGetSettings:
    """Test the cached get_settings function."""

    def test_get_settings_returns_appsettings(self) -> None:
        """get_settings should return an AppSettings instance."""
        settings = get_settings()
        assert isinstance(settings, AppSettings)

    def test_get_settings_is_cached(self) -> None:
        """Multiple calls should return the same instance."""
        s1 = get_settings()
        s2 = get_settings()
        assert s1 is s2

    def test_reset_settings_cache_clears_cache(self) -> None:
        """reset_settings_cache should allow creating a new instance."""
        reset_settings_cache()
        s2 = get_settings()
        # After reset, they might be different instances
        # (depends on whether env changed)
        assert isinstance(s2, AppSettings)


def test_default_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in ("LLM_PROVIDER", "LLM_MODEL", "LLM_TEMPERATURE", "OPENAI_API_KEY"):
        monkeypatch.delenv(key, raising=False)

    # `_env_file` is a real pydantic-settings v2 init kwarg used to disable
    # .env loading in tests; the runtime stubs expose it but the type stubs
    # Pylance ships do not, so the call is annotated to suppress the warning.
    settings = AppSettings(_env_file=None)  # type: ignore[call-arg]
    assert settings.llm_provider == LLMProviderEnum.GEMINI
    assert settings.llm_model == "gpt-4o-mini"
    assert settings.llm_temperature == 0.0
    assert settings.llm_max_tokens is None
    assert settings.openai_api_key is None
    assert settings.openai_base_url == DEFAULT_BASE_URLS[LLMProviderEnum.OPENAI]


def test_env_overrides_and_secret_str(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "openrouter")
    monkeypatch.setenv("LLM_MODEL", "openrouter/auto")
    monkeypatch.setenv("LLM_TEMPERATURE", "0.7")
    monkeypatch.setenv("LLM_MAX_TOKENS", "512")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test-secret-key")

    settings = AppSettings(_env_file=None)  # type: ignore[call-arg]
    assert settings.llm_provider == LLMProviderEnum.OPENROUTER
    assert settings.llm_model == "openrouter/auto"
    assert settings.llm_temperature == 0.7
    assert settings.llm_max_tokens == 512
    assert settings.openrouter_api_key is not None
    assert settings.openrouter_api_key.get_secret_value() == "sk-test-secret-key"
    assert "sk-test-secret-key" not in str(settings.openrouter_api_key)


def test_invalid_provider_raises_validation_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "invalid-provider")

    with pytest.raises(ValidationError):
        AppSettings(_env_file=None)  # type: ignore[call-arg]


def test_get_settings_caches_and_reset_clears(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_MODEL", "model-v1")
    first = get_settings()
    assert first.llm_model == "model-v1"

    monkeypatch.setenv("LLM_MODEL", "model-v2")
    assert get_settings() is first
    assert get_settings().llm_model == "model-v1"

    reset_settings_cache()
    refreshed = get_settings()
    assert refreshed is not first
    assert refreshed.llm_model == "model-v2"


def test_default_models_exist_for_all_providers() -> None:
    for provider in LLMProviderEnum:
        assert provider in DEFAULT_MODELS
        assert provider in DEFAULT_BASE_URLS
