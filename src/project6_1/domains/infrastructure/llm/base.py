"""Base class for LLM providers that handles retries, logging, and async execution."""

from __future__ import annotations

import asyncio
import time
from abc import abstractmethod

from ....core.config.settings import AppSettings
from ....core.exceptions.llm import LLMInvalidRequestError
from ....core.logging.setup import get_logger
from ....core.resilience.retry import with_retry
from ...interfaces.llm.base import BaseLLM, Message


class BaseLangChainLLM(BaseLLM):
    """Base adapter that wraps provider calls with automatic retries and logging.

    Subclasses must define `PROVIDER`, `DEFAULT_MODEL`, and implement `_generate()`.
    """

    PROVIDER: str = "base"
    DEFAULT_MODEL: str = ""

    def __init__(self, settings: AppSettings) -> None:
        self._settings = settings
        self._model_name = self._get_configured_model_name()
        self._model_name = self._resolve_model_name()
        self._log = get_logger().bind(provider=self.PROVIDER, model=self._model_name)
        # Validated (and provider-capped) output token budget, resolved
        # once at startup: a bad LLM_MAX_TOKENS fails fast with a clear
        # message instead of a cryptic provider 400 mid-request.
        self._max_output_tokens = self._resolve_max_output_tokens()

    @abstractmethod
    def _get_configured_model_name(self) -> str:
        """Return the configured model name, or fall back to the provider default."""
        raise NotImplementedError

    @abstractmethod
    def _generate(self, messages: list[Message]) -> str:
        """Call the specific LLM provider and return the text response."""
        raise NotImplementedError

    def _resolve_model_name(self) -> str:
        """Return the configured model name or fall back to `DEFAULT_MODEL`."""
        return self._settings.llm_model or self.DEFAULT_MODEL

    def _resolve_max_output_tokens(self) -> int | None:
        """Validate LLM_MAX_TOKENS and clamp it to the model's output limit.

        Providers reject out-of-range values with a hard 400 that the
        retry logic (correctly) never retries, so an oversized setting
        would crash every long request. Catching it here turns that into
        a startup error (invalid value) or a logged clamp (value above
        the model's documented maximum).
        """
        raw = self._settings.llm_max_tokens
        if raw is None:
            return None
        # bool is an int subclass at runtime — reject it explicitly; the
        # int type itself is guaranteed by pydantic validation.
        if isinstance(raw, bool) or raw < 1:
            raise LLMInvalidRequestError(
                f"LLM_MAX_TOKENS must be a positive integer or unset, got {raw!r}. "
                f"Fix: set LLM_MAX_TOKENS in .env to a positive whole number "
                f"(output tokens) or remove the variable to use the provider default."
            )

        limit = self._output_token_limit()
        if limit is not None and raw > limit:
            self._log.warning(
                "llm_max_tokens_clamped",
                configured=raw,
                clamped_to=limit,
                model=self._model_name,
            )
            return limit
        return raw

    def _output_token_limit(self) -> int | None:
        """The configured model's maximum output tokens, if this provider knows it.

        None means "provider-specific / unknown" — the provider then
        enforces its own limit and its error surfaces unchanged.
        """
        return None

    async def generate(self, messages: list[Message]) -> str:
        """Generate a response from the LLM with automatic retries and latency logging."""
        started = time.perf_counter()
        error: Exception | None = None

        async def _call_with_retry() -> str:
            return await self._async_wrap(messages)

        try:
            text = await with_retry(
                _call_with_retry,
                max_attempts=max(1, self._settings.llm_max_retries),
            )
            return text
        except Exception as exc:
            error = exc
            raise
        finally:
            latency_ms = round((time.perf_counter() - started) * 1000, 2)
            if error is not None:
                self._log.error(
                    "llm_call",
                    latency_ms=latency_ms,
                    message_count=len(messages),
                    error=f"{type(error).__name__}: {error}",
                    error_type=type(error).__name__,
                )
            else:
                self._log.info(
                    "llm_call",
                    latency_ms=latency_ms,
                    message_count=len(messages),
                )

    async def _async_wrap(self, messages: list[Message]) -> str:
        """Run the synchronous `_generate()` method in a background thread."""
        return await asyncio.to_thread(self._generate, messages)

    def _require_key(self) -> str | None:
        """Return the API key for the specific provider, or `None` if missing."""
        raise NotImplementedError
