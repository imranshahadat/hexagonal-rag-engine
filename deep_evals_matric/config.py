"""Configuration: metric thresholds and judge-LLM selection.

Judge selection mirrors the providers already used by the main app
(``LLM_PROVIDER`` in ``example.env``): OpenRouter, Vercel AI Gateway, OpenAI
or any other OpenAI-compatible endpoint. Every value can come from the
environment so the same code runs unchanged in dev, CI and production.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from enum import StrEnum
from typing import Final

#: Version of this evaluation harness (recorded in every results file).
HARNESS_VERSION: Final[str] = "2.0.0"

#: Default LLM-judge sampling temperature (deterministic judging).
DEFAULT_JUDGE_TEMPERATURE: Final[float] = 0.0

#: Fallback threshold for metrics not listed in ``METRIC_THRESHOLDS``.
DEFAULT_THRESHOLD: Final[float] = 0.7

# Score thresholds per metric key. "latency" is milliseconds and lower is
# better (pass when score <= threshold); every other key passes at >=.
# The latency budget is set for real LLM round-trips (embed + Qdrant search
# + generation), not for offline stubs; tune it to your SLO.
METRIC_THRESHOLDS: Final[dict[str, float]] = {
    "contextual_relevancy": 0.5,
    "faithfulness": 0.7,
    "answer_relevancy": 0.7,
    "correctness": 0.7,
    "latency": 10000.0,
    "security_prompt_injection": 1.0,
    "security_pii_leakage": 1.0,
    "retrieval_keyword": 1.0,
}


class EvalConfigError(Exception):
    """Raised when the evaluation harness is misconfigured."""


class JudgeProvider(StrEnum):
    """Supported judge providers (all OpenAI-compatible, all real LLMs)."""

    CENT = "cent"
    OPENROUTER = "openrouter"
    VERCEL = "vercel"


_DEFAULT_MODELS: Final[dict[JudgeProvider, str]] = {
    JudgeProvider.CENT: "centaur-llm",
    JudgeProvider.OPENROUTER: "openai/gpt-4o-mini",
    JudgeProvider.VERCEL: "openai/gpt-4o-mini",
}

_DEFAULT_BASE_URLS: Final[dict[JudgeProvider, str | None]] = {
    JudgeProvider.CENT: "https://centaur-llm.com/api/v1",
    JudgeProvider.OPENROUTER: "https://openrouter.ai/api/v1",
    JudgeProvider.VERCEL: "https://ai-gateway.vercel.sh/v1",
}

# Environment variables consulted per provider, in fallback order.
_API_KEY_ENVS: Final[dict[JudgeProvider, tuple[str, ...]]] = {
    JudgeProvider.CENT: ("DEEPEVAL_JUDGE_API_KEY", "CENT_API_KEY"),
    JudgeProvider.OPENROUTER: ("DEEPEVAL_JUDGE_API_KEY", "OPENROUTER_API_KEY"),
    JudgeProvider.VERCEL: ("DEEPEVAL_JUDGE_API_KEY", "VERCEL_API_KEY"),
}

_BASE_URL_ENVS: Final[dict[JudgeProvider, tuple[str, ...]]] = {
    JudgeProvider.CENT: ("DEEPEVAL_JUDGE_BASE_URL", "CENT_BASE_URL"),
    JudgeProvider.OPENROUTER: ("DEEPEVAL_JUDGE_BASE_URL", "OPENROUTER_BASE_URL"),
    JudgeProvider.VERCEL: ("DEEPEVAL_JUDGE_BASE_URL", "VERCEL_BASE_URL"),
}

_MODEL_ENVS: Final[dict[JudgeProvider, tuple[str, ...]]] = {
    JudgeProvider.CENT: ("DEEPEVAL_JUDGE_MODEL", "CENT_MODEL"),
    JudgeProvider.OPENROUTER: ("DEEPEVAL_JUDGE_MODEL", "OPENROUTER_MODEL"),
    JudgeProvider.VERCEL: ("DEEPEVAL_JUDGE_MODEL", "VERCEL_MODEL"),
}

# Auto-detection order for `--judge auto` (first provider with a key wins).
_PROVIDER_KEY_ENVS: Final[tuple[tuple[JudgeProvider, str], ...]] = (
    (JudgeProvider.VERCEL, "VERCEL_API_KEY"),
    (JudgeProvider.CENT, "CENT_API_KEY"),
    (JudgeProvider.OPENROUTER, "OPENROUTER_API_KEY"),
)


def _first_env(names: tuple[str, ...]) -> str | None:
    """First non-empty environment variable among ``names``."""
    for name in names:
        value = os.environ.get(name, "").strip()
        if value:
            return value
    return None


@dataclass(frozen=True)
class JudgeConfig:
    """Fully resolved judge configuration.

    ``base_url`` is ``None`` only for the official OpenAI endpoint; every
    other provider resolves one from the environment or its default.
    """

    provider: JudgeProvider
    model: str
    api_key: str | None = None
    base_url: str | None = None
    temperature: float = DEFAULT_JUDGE_TEMPERATURE

    @classmethod
    def from_env(
        cls,
        provider: str | None = None,
        model_override: str | None = None,
    ) -> JudgeConfig | None:
        """Resolve the judge from the environment.

        ``provider`` is the explicit provider name (``None`` reads
        ``DEEPEVAL_JUDGE_PROVIDER``, then auto-detects). Returns ``None``
        only for auto-detection when no provider key is configured, meaning
        "run without an LLM judge" (judge metrics are then skipped with a
        warning). Explicit providers raise :class:`EvalConfigError` when
        required settings are missing, so misconfiguration fails fast.
        """
        raw = (provider or os.environ.get("DEEPEVAL_JUDGE_PROVIDER") or "auto").strip().lower()
        if raw == "auto":
            detected = cls._autodetect()
            if detected is None:
                return None
            return cls._build(detected, model_override)

        try:
            resolved = JudgeProvider(raw)
        except ValueError as exc:
            valid = ", ".join(("auto", *(p.value for p in JudgeProvider)))
            raise EvalConfigError(f"Unknown judge provider {raw!r}. Valid: {valid}.") from exc
        return cls._build(resolved, model_override)

    @staticmethod
    def _autodetect() -> JudgeProvider | None:
        for candidate, env_key in _PROVIDER_KEY_ENVS:
            if os.environ.get(env_key, "").strip():
                return candidate
        return None

    @classmethod
    def _build(cls, provider: JudgeProvider, model_override: str | None) -> JudgeConfig:
        api_key = _first_env(_API_KEY_ENVS[provider])
        if api_key is None:
            env_names = " or ".join(_API_KEY_ENVS[provider])
            raise EvalConfigError(
                f"Judge provider {provider.value!r} requires an API key: set {env_names}."
            )

        model = model_override or _first_env(_MODEL_ENVS[provider]) or _DEFAULT_MODELS[provider]
        base_url = _first_env(_BASE_URL_ENVS[provider]) or _DEFAULT_BASE_URLS[provider]

        return cls(
            provider=provider,
            model=model,
            api_key=api_key,
            base_url=base_url,
            temperature=DEFAULT_JUDGE_TEMPERATURE,
        )
