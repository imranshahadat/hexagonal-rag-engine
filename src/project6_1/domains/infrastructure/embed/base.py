"""Base embedding adapter for LangChain-compatible providers.

Provides shared retry logic, latency logging, and non-blocking execution.
Subclasses implement `_generate_embedding_sync()` for provider-specific calls.
"""

from __future__ import annotations

import asyncio
import time
from abc import abstractmethod

import numpy as np

from ....core.config.settings import AppSettings
from ....core.exceptions.llm import LLMError
from ....core.logging.setup import get_logger
from ....core.observability import compute_usage, estimate_text_tokens, trace_span
from ....core.resilience.retry import with_retry
from ...interfaces.embed.base import BaseEmbed, EmbedRequest


class BaseLangChainEmbed(BaseEmbed):
    """Shared base class for LangChain embedding providers."""

    PROVIDER: str = "base"
    DEFAULT_EMBED_MODEL: str = ""

    def __init__(self, settings: AppSettings) -> None:
        self._settings = settings
        self._embed_model_name = self._get_configured_model_name()

        self._log = get_logger().bind(
            provider=self.PROVIDER,
            model=self._embed_model_name,
        )

    @abstractmethod
    def _generate_embedding_sync(self, request: EmbedRequest) -> list[float]:
        """Synchronously call the provider SDK to produce an embedding vector."""
        raise NotImplementedError

    async def generate_embedding(self, request: EmbedRequest) -> list[float]:
        """Generate an embedding vector with automatic retries and latency logging."""
        started = time.perf_counter()
        error: Exception | None = None

        # Create an async wrapper that properly awaits the thread call
        async def _call_with_retry():
            return await asyncio.to_thread(self._generate_embedding_sync, request)

        try:
            text_preview = request["text"][:500]
            async with trace_span(
                f"embed.{self.PROVIDER}.generate",
                run_type="embedding",
                inputs={"text": text_preview, "text_length": len(request["text"])},
                tags=[f"provider:{self.PROVIDER}", f"model:{self._embed_model_name}"],
                metadata={
                    "ls_model_name": self._embed_model_name,
                    "ls_provider": self.PROVIDER,
                },
                settings=self._settings,
            ) as span:
                result = await with_retry(
                    _call_with_retry, max_attempts=max(1, self._settings.llm_max_retries)
                )
                normalized = self._normalize_vector(result)
                usage = compute_usage(
                    self._embed_model_name,
                    input_tokens=estimate_text_tokens(request["text"]),
                    output_tokens=0,
                )
                span.record_llm_usage(
                    usage,
                    model_name=self._embed_model_name,
                    provider=self.PROVIDER,
                    hyperparameters={"usage_estimated": True},
                )
                span.set_outputs({"dimensions": len(normalized)})
                return normalized
        except Exception as exc:
            error = exc
            raise
        finally:
            latency_ms = round((time.perf_counter() - started) * 1000, 2)

            if error is not None:
                self._log.error(
                    "embedding_call",
                    latency_ms=latency_ms,
                    error=f"{type(error).__name__}: {error}",
                    error_type=type(error).__name__,
                )
            else:
                self._log.info(
                    "embedding_call",
                    latency_ms=latency_ms,
                )

    def _normalize_vector(self, vector: list[float]) -> list[float]:
        """Validate the provider output and cast it to float32 precision.

        Providers return Python floats (64-bit doubles). Qdrant stores
        vectors as float32 and the Redis cache indexes them as float32
        blobs; casting here means every downstream payload is exactly
        float32 — half the bytes on the wire and in storage — and no
        float64-only values that a float32 consumer would round
        differently. NaN/Inf or empty responses are rejected before they
        can poison the vector store.
        """
        array = np.asarray(vector, dtype=np.float32)
        if array.ndim != 1 or array.size == 0:
            raise LLMError(
                f"embedding provider returned an invalid vector (shape {array.shape})",
                provider=self.PROVIDER,
            )
        if not np.all(np.isfinite(array)):
            raise LLMError(
                "embedding provider returned NaN/Inf values in the vector",
                provider=self.PROVIDER,
            )
        return array.tolist()

    @abstractmethod
    def _get_configured_model_name(self) -> str:
        """Return the embedding model name from settings or the provider default."""
        raise NotImplementedError

    @abstractmethod
    def _get_provider_api_key(self) -> str | None:
        """Return the provider API key from settings, or None if not needed."""
        raise NotImplementedError
