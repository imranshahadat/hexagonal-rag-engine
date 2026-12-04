"""Cohere chat adapter — Cohere chat API built on LangChain."""

from __future__ import annotations

from ....core.exceptions.llm import LLMError
from ...interfaces.llm.base import Message
from ..shared.langchain_messages import (
    convert_message_to_langchain,
    extract_text_from_content,
)
from .base import BaseLangChainLLM


class CohereLLM(BaseLangChainLLM):
    """Adapter that calls the Cohere chat API."""

    PROVIDER = "cohere"
    DEFAULT_MODEL = "command-r-plus"

    def _get_configured_model_name(self) -> str:
        """Return the Cohere model name from settings, or use the default.

        Cohere keeps its models in ``cohere_*`` settings; the LLM model
        rides on ``llm_model`` when the caller sets one explicitly.
        """
        return self._settings.llm_model or self.DEFAULT_MODEL

    def _generate(self, messages: list[Message]) -> str:
        """Send chat messages to Cohere and return the text reply."""
        try:
            from langchain_cohere import ChatCohere
        except ImportError as err:  # pragma: no cover
            raise LLMError(
                "langchain-cohere is not installed; run `uv sync --extra cohere`",
                provider=self.PROVIDER,
            ) from err

        langchain_messages = [convert_message_to_langchain(msg) for msg in messages]

        try:
            client = ChatCohere(
                model=self._model_name,
                base_url=self._settings.co_api_url,
                temperature=self._settings.llm_temperature,
                timeout_seconds=self._settings.llm_timeout,
                # ChatCohere exposes no output-token parameter, so
                # LLM_MAX_TOKENS cannot be honored by this adapter (the
                # other adapters apply it via their validated budget).
            )
            response = client.invoke(langchain_messages)
        except Exception as err:
            # One line — picks LLMAuthError / LLMRateLimitError / etc. automatically.
            raise LLMError.from_provider_error(err, provider=self.PROVIDER) from err

        self._record_response_usage(response)
        return extract_text_from_content(
            response.content,
            provider_name=self.PROVIDER,
        )
