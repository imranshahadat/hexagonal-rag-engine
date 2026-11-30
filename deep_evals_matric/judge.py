"""Judge LLM construction.

Any OpenAI-compatible provider acts as the DeepEval judge: OpenAI,
OpenRouter, the Vercel AI Gateway, or a custom endpoint (Ollama, vLLM,
LiteLLM proxy, Groq, Together, ...). They all reuse DeepEval's own
``OpenAIModel`` (which brings retries, timeouts, cost tracking and secret
handling) pointed at the provider's ``base_url``.

There is no mock judge: every run scores with a real LLM. Auto-detection
(``--judge auto``) picks the first provider whose API key is configured in
the environment; when no key is present the judge is ``None`` and the
judge-based metrics are skipped with a warning.
"""

from __future__ import annotations

import logging

from deepeval.models import DeepEvalBaseLLM, OpenAIModel

from .config import EvalConfigError, JudgeConfig

logger = logging.getLogger(__name__)


def create_judge(config: JudgeConfig) -> DeepEvalBaseLLM:
    """Build the judge LLM described by ``config``.

    Raises :class:`EvalConfigError` when the provider client cannot be
    initialized, so misconfiguration fails before any case is evaluated.
    """
    logger.info(
        "Using %s judge model %r (base_url=%s)",
        config.provider.value,
        config.model,
        config.base_url or "default",
    )
    try:
        return OpenAIModel(
            model=config.model,
            api_key=config.api_key,
            base_url=config.base_url,
            temperature=config.temperature,
        )
    except Exception as exc:
        raise EvalConfigError(
            f"Failed to initialize {config.provider.value} judge {config.model!r}: {exc}"
        ) from exc
