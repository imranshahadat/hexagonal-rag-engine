"""Base class for LLM providers that handles retries, logging, tracing, and async execution."""

from __future__ import annotations

import asyncio
import contextvars
import time
from abc import abstractmethod
from collections.abc import AsyncIterator, Iterator
from typing import Any

from ....core.config.settings import AppSettings
from ....core.exceptions.llm import LLMInvalidRequestError
from ....core.logging.setup import get_logger
from ....core.observability import (
    TokenUsage,
    compute_usage,
    estimate_text_tokens,
    extract_langchain_usage,
    suppress_langchain_tracing,
    trace_span,
)
from ....core.resilience.retry import with_retry
from ...interfaces.llm.base import BaseLLM, Message

# Per-call mutable sink propagated into asyncio.to_thread() worker threads so
# concurrent calls on the same adapter never race when capturing SDK usage.
_ACTIVE_USAGE_SINK: contextvars.ContextVar[list[TokenUsage] | None] = contextvars.ContextVar(
    "project6_1_llm_usage_sink",
    default=None,
)


class BaseLangChainLLM(BaseLLM):
    """Base adapter that wraps provider calls with retries, logging, and LangSmith tracing.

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

    def _stream_sync(self, messages: list[Message]) -> Iterator[str]:
        """Yield text chunks synchronously; subclasses may override for true streaming."""
        yield self._generate(messages)

    def _record_response_usage(self, response: Any) -> None:
        """Extract provider token usage from a LangChain response into the active span sink."""
        sink = _ACTIVE_USAGE_SINK.get()
        if sink is None:
            return
        usage = extract_langchain_usage(response, model=self._model_name)
        if usage is not None:
            sink.append(usage)

    def _hyperparameters(self) -> dict[str, Any]:
        """Runtime LLM hyperparameters recorded on LangSmith LLM runs."""
        params: dict[str, Any] = {
            "ls_temperature": self._settings.llm_temperature,
            "llm_timeout": self._settings.llm_timeout,
            "llm_max_retries": self._settings.llm_max_retries,
        }
        if self._max_output_tokens is not None:
            params["ls_max_tokens"] = self._max_output_tokens
        return params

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
        """Generate a response from the LLM with retries, latency logging, and LangSmith tracing."""
        started = time.perf_counter()
        error: Exception | None = None
        usage_bucket: list[TokenUsage] = []
        sink_token = _ACTIVE_USAGE_SINK.set(usage_bucket)

        async def _call_with_retry() -> str:
            return await self._async_wrap(messages)

        try:
            async with trace_span(
                f"llm.{self.PROVIDER}.generate",
                run_type="llm",
                inputs={"messages": [dict(m) for m in messages]},
                tags=[f"provider:{self.PROVIDER}", f"model:{self._model_name}"],
                metadata={
                    "ls_model_name": self._model_name,
                    "ls_provider": self.PROVIDER,
                    "message_count": len(messages),
                    **self._hyperparameters(),
                },
                settings=self._settings,
            ) as span:
                text = await with_retry(
                    _call_with_retry,
                    max_attempts=max(1, self._settings.llm_max_retries),
                )
                usage = usage_bucket[-1] if usage_bucket else None
                estimated = usage is None
                if usage is None:
                    prompt_text = "\n".join(str(m.get("content", "")) for m in messages)
                    usage = compute_usage(
                        self._model_name,
                        input_tokens=estimate_text_tokens(prompt_text),
                        output_tokens=estimate_text_tokens(text),
                    )
                span.record_llm_usage(
                    usage,
                    model_name=self._model_name,
                    provider=self.PROVIDER,
                    hyperparameters={
                        **self._hyperparameters(),
                        "usage_estimated": estimated,
                    },
                )
                span.set_outputs({"content": text})
                return text
        except Exception as exc:
            error = exc
            raise
        finally:
            _ACTIVE_USAGE_SINK.reset(sink_token)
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

    async def astream(self, messages: list[Message]) -> AsyncIterator[str]:
        """Stream response chunks asynchronously while tracking TTFT (``first_token_time``)."""
        usage_bucket: list[TokenUsage] = []
        sink_token = _ACTIVE_USAGE_SINK.set(usage_bucket)
        collected: list[str] = []

        try:
            async with trace_span(
                f"llm.{self.PROVIDER}.stream",
                run_type="llm",
                inputs={"messages": [dict(m) for m in messages]},
                tags=[f"provider:{self.PROVIDER}", f"model:{self._model_name}", "streaming"],
                metadata={
                    "ls_model_name": self._model_name,
                    "ls_provider": self.PROVIDER,
                    "message_count": len(messages),
                    **self._hyperparameters(),
                },
                settings=self._settings,
            ) as span:
                queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
                loop = asyncio.get_running_loop()

                def _producer() -> None:
                    try:
                        with suppress_langchain_tracing():
                            for chunk in self._stream_sync(messages):
                                loop.call_soon_threadsafe(queue.put_nowait, ("chunk", chunk))
                    except Exception as exc:
                        loop.call_soon_threadsafe(queue.put_nowait, ("error", exc))
                    finally:
                        loop.call_soon_threadsafe(queue.put_nowait, ("done", None))

                worker = asyncio.create_task(asyncio.to_thread(_producer))
                try:
                    while True:
                        kind, payload = await queue.get()
                        if kind == "chunk":
                            chunk_text = str(payload)
                            if chunk_text:
                                span.record_first_token()
                                collected.append(chunk_text)
                                yield chunk_text
                        elif kind == "error":
                            raise payload
                        else:
                            break
                finally:
                    await worker

                full_text = "".join(collected)
                usage = usage_bucket[-1] if usage_bucket else None
                estimated = usage is None
                if usage is None:
                    prompt_text = "\n".join(str(m.get("content", "")) for m in messages)
                    usage = compute_usage(
                        self._model_name,
                        input_tokens=estimate_text_tokens(prompt_text),
                        output_tokens=estimate_text_tokens(full_text),
                    )
                span.record_llm_usage(
                    usage,
                    model_name=self._model_name,
                    provider=self.PROVIDER,
                    hyperparameters={
                        **self._hyperparameters(),
                        "usage_estimated": estimated,
                    },
                )
                span.set_outputs({"content": full_text})
        finally:
            _ACTIVE_USAGE_SINK.reset(sink_token)

    async def _async_wrap(self, messages: list[Message]) -> str:
        """Run ``_generate()`` in a background thread without duplicate LangChain tracing."""

        def _run_without_duplicate_trace() -> str:
            with suppress_langchain_tracing():
                return self._generate(messages)

        return await asyncio.to_thread(_run_without_duplicate_trace)

    def _require_key(self) -> str | None:
        """Return the API key for the specific provider, or `None` if missing."""
        raise NotImplementedError
