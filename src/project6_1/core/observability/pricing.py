"""Token accounting and USD cost estimation for LLM, embedding, and rerank models.

Normalizes provider-specific usage payloads (LangChain ``AIMessage.usage_metadata``,
OpenAI-compatible ``response_metadata``, and Google ``google-genai``
``usage_metadata``) into a single :class:`TokenUsage` record that exports directly
to LangSmith's ``UsageMetadata`` schema (including cached-input, reasoning-token,
and USD cost fields).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Final, cast


@dataclass(frozen=True)
class ModelPricing:
    """Per-million-token USD pricing for one model."""

    input_per_1m: float
    output_per_1m: float
    cached_input_per_1m: float | None = None

    @property
    def effective_cached_input_per_1m(self) -> float:
        """Cached input rate, defaulting to 50% of standard input pricing."""
        if self.cached_input_per_1m is not None:
            return self.cached_input_per_1m
        return self.input_per_1m * 0.5


# Reference pricing table (USD per 1M tokens) covering providers wired in project6_1.
# Keys are normalized lowercase model identifiers without gateway prefixes.
MODEL_PRICING_USD: Final[dict[str, ModelPricing]] = {
    # OpenAI chat & reasoning models
    "gpt-4o-mini": ModelPricing(0.15, 0.60, 0.075),
    "gpt-4o": ModelPricing(2.50, 10.00, 1.25),
    "gpt-4.1-nano": ModelPricing(0.10, 0.40, 0.025),
    "gpt-4.1-mini": ModelPricing(0.40, 1.60, 0.10),
    "gpt-4.1": ModelPricing(2.00, 8.00, 0.50),
    "o3-mini": ModelPricing(1.10, 4.40, 0.55),
    "o4-mini": ModelPricing(1.10, 4.40, 0.275),
    # Google Gemini models
    "gemini-1.5-flash-8b": ModelPricing(0.0375, 0.15, 0.01),
    "gemini-1.5-flash": ModelPricing(0.075, 0.30, 0.01875),
    "gemini-1.5-pro": ModelPricing(1.25, 5.00, 0.3125),
    "gemini-2.0-flash-lite": ModelPricing(0.075, 0.30, 0.01875),
    "gemini-2.0-flash": ModelPricing(0.10, 0.40, 0.025),
    "gemini-2.5-flash": ModelPricing(0.15, 0.60, 0.0375),
    "gemini-2.5-pro": ModelPricing(1.25, 10.00, 0.3125),
    # Anthropic Claude models (via gateway or direct)
    "claude-3-5-haiku": ModelPricing(0.80, 4.00, 0.08),
    "claude-3-5-sonnet": ModelPricing(3.00, 15.00, 0.30),
    "claude-3-7-sonnet": ModelPricing(3.00, 15.00, 0.30),
    "claude-sonnet-4": ModelPricing(3.00, 15.00, 0.30),
    # Cohere chat models
    "command-r-plus": ModelPricing(2.50, 10.00),
    "command-r": ModelPricing(0.15, 0.60),
    "command-a": ModelPricing(2.50, 10.00),
    # Embedding models (output_per_1m = 0)
    "text-embedding-3-small": ModelPricing(0.02, 0.0),
    "text-embedding-3-large": ModelPricing(0.13, 0.0),
    "gemini-embedding-001": ModelPricing(0.15, 0.0),
    "text-embedding-004": ModelPricing(0.025, 0.0),
    "embed-v5.0-fast": ModelPricing(0.10, 0.0),
    "embed-v4.0": ModelPricing(0.12, 0.0),
    # Local / test models
    "fake": ModelPricing(0.0, 0.0, 0.0),
}

_GATEWAY_PREFIXES: Final[tuple[str, ...]] = (
    "openai/",
    "google/",
    "anthropic/",
    "cohere/",
    "meta-llama/",
    "mistralai/",
    "vercel/",
)


@dataclass(frozen=True)
class TokenUsage:
    """Normalized token usage and optional USD cost breakdown for one model call."""

    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    cached_input_tokens: int = 0
    cache_creation_tokens: int = 0
    reasoning_tokens: int = 0
    input_cost_usd: float | None = None
    output_cost_usd: float | None = None
    total_cost_usd: float | None = None

    def to_langsmith_usage_metadata(self) -> dict[str, Any]:
        """Convert to LangSmith's ``UsageMetadata`` dictionary format."""
        total = self.total_tokens or (self.input_tokens + self.output_tokens)
        payload: dict[str, Any] = {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": total,
        }
        input_details: dict[str, int] = {}
        if self.cached_input_tokens > 0:
            input_details["cache_read"] = self.cached_input_tokens
        if self.cache_creation_tokens > 0:
            input_details["cache_creation"] = self.cache_creation_tokens
        if input_details:
            payload["input_token_details"] = input_details

        output_details: dict[str, int] = {}
        if self.reasoning_tokens > 0:
            output_details["reasoning"] = self.reasoning_tokens
        if output_details:
            payload["output_token_details"] = output_details

        if self.input_cost_usd is not None:
            payload["input_cost"] = round(self.input_cost_usd, 8)
        if self.output_cost_usd is not None:
            payload["output_cost"] = round(self.output_cost_usd, 8)
        if self.total_cost_usd is not None:
            payload["total_cost"] = round(self.total_cost_usd, 8)
        return payload


def normalize_model_name(model: str) -> str:
    """Strip gateway prefixes (e.g. ``openai/``) and lowercase the model name."""
    cleaned = model.strip().lower()
    for prefix in _GATEWAY_PREFIXES:
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix) :]
            break
    # Remove OpenRouter routing suffixes such as `:free` or `:nitro`.
    if ":" in cleaned:
        cleaned = cleaned.split(":", 1)[0]
    return cleaned


def lookup_pricing(model: str) -> ModelPricing | None:
    """Find pricing for ``model`` by exact match or longest version prefix."""
    normalized = normalize_model_name(model)
    if not normalized:
        return None
    if normalized in MODEL_PRICING_USD:
        return MODEL_PRICING_USD[normalized]
    matches = [
        (len(prefix), pricing)
        for prefix, pricing in MODEL_PRICING_USD.items()
        if normalized.startswith(prefix)
    ]
    if not matches:
        return None
    matches.sort(key=lambda item: item[0], reverse=True)
    return matches[0][1]


def estimate_cost_usd(
    model: str,
    *,
    input_tokens: int,
    output_tokens: int,
    cached_input_tokens: int = 0,
) -> tuple[float | None, float | None, float | None]:
    """Estimate ``(input_cost, output_cost, total_cost)`` in USD for a model call."""
    pricing = lookup_pricing(model)
    if pricing is None:
        return None, None, None

    cached = max(0, min(cached_input_tokens, input_tokens))
    uncached = max(0, input_tokens - cached)
    input_cost = (
        uncached / 1_000_000.0 * pricing.input_per_1m
        + cached / 1_000_000.0 * pricing.effective_cached_input_per_1m
    )
    output_cost = max(0, output_tokens) / 1_000_000.0 * pricing.output_per_1m
    return input_cost, output_cost, input_cost + output_cost


def compute_usage(
    model: str,
    *,
    input_tokens: int,
    output_tokens: int,
    total_tokens: int | None = None,
    cached_input_tokens: int = 0,
    cache_creation_tokens: int = 0,
    reasoning_tokens: int = 0,
) -> TokenUsage:
    """Build a :class:`TokenUsage` with computed USD cost fields."""
    in_tok = max(0, int(input_tokens))
    out_tok = max(0, int(output_tokens))
    tot_tok = max(0, int(total_tokens)) if total_tokens is not None else in_tok + out_tok
    cached_tok = max(0, int(cached_input_tokens))
    cache_create_tok = max(0, int(cache_creation_tokens))
    reason_tok = max(0, int(reasoning_tokens))

    in_cost, out_cost, tot_cost = estimate_cost_usd(
        model,
        input_tokens=in_tok,
        output_tokens=out_tok,
        cached_input_tokens=cached_tok,
    )
    return TokenUsage(
        input_tokens=in_tok,
        output_tokens=out_tok,
        total_tokens=tot_tok,
        cached_input_tokens=cached_tok,
        cache_creation_tokens=cache_create_tok,
        reasoning_tokens=reason_tok,
        input_cost_usd=in_cost,
        output_cost_usd=out_cost,
        total_cost_usd=tot_cost,
    )


def estimate_text_tokens(text: str) -> int:
    """Lightweight chars/4 fallback token estimator when providers omit usage."""
    stripped = text.strip()
    if not stripped:
        return 0
    return max(1, len(stripped) // 4)


def _as_int(value: Any) -> int:
    try:
        return int(value) if value is not None else 0
    except (TypeError, ValueError):
        return 0


def extract_langchain_usage(response: Any, *, model: str) -> TokenUsage | None:
    """Extract :class:`TokenUsage` from a LangChain ``AIMessage`` response."""
    raw_usage_meta = getattr(response, "usage_metadata", None)
    if isinstance(raw_usage_meta, dict) and (
        "input_tokens" in raw_usage_meta or "output_tokens" in raw_usage_meta
    ):
        usage_meta = cast("dict[str, Any]", raw_usage_meta)
        raw_in_details = usage_meta.get("input_token_details")
        raw_out_details = usage_meta.get("output_token_details")
        input_details = (
            cast("dict[str, Any]", raw_in_details) if isinstance(raw_in_details, dict) else {}
        )
        output_details = (
            cast("dict[str, Any]", raw_out_details) if isinstance(raw_out_details, dict) else {}
        )
        return compute_usage(
            model,
            input_tokens=_as_int(usage_meta.get("input_tokens")),
            output_tokens=_as_int(usage_meta.get("output_tokens")),
            total_tokens=_as_int(usage_meta.get("total_tokens")) or None,
            cached_input_tokens=_as_int(input_details.get("cache_read")),
            cache_creation_tokens=_as_int(input_details.get("cache_creation")),
            reasoning_tokens=_as_int(output_details.get("reasoning")),
        )

    # Fallback: OpenAI-compatible or Cohere response_metadata dicts
    raw_resp_meta = getattr(response, "response_metadata", None)
    if isinstance(raw_resp_meta, dict):
        resp_meta = cast("dict[str, Any]", raw_resp_meta)
        raw_token_usage = resp_meta.get("token_usage") or resp_meta.get("usage")
        if isinstance(raw_token_usage, dict):
            token_usage = cast("dict[str, Any]", raw_token_usage)
            raw_prompt_details = token_usage.get("prompt_tokens_details")
            raw_comp_details = token_usage.get("completion_tokens_details")
            prompt_details = (
                cast("dict[str, Any]", raw_prompt_details)
                if isinstance(raw_prompt_details, dict)
                else {}
            )
            comp_details = (
                cast("dict[str, Any]", raw_comp_details)
                if isinstance(raw_comp_details, dict)
                else {}
            )
            in_tok = _as_int(token_usage.get("prompt_tokens") or token_usage.get("input_tokens"))
            out_tok = _as_int(
                token_usage.get("completion_tokens") or token_usage.get("output_tokens")
            )
            tot_tok = _as_int(token_usage.get("total_tokens")) or (in_tok + out_tok)
            if in_tok or out_tok or tot_tok:
                return compute_usage(
                    model,
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    total_tokens=tot_tok,
                    cached_input_tokens=_as_int(prompt_details.get("cached_tokens")),
                    reasoning_tokens=_as_int(comp_details.get("reasoning_tokens")),
                )
    return None


def extract_gemini_usage(
    response: Any,
    *,
    model: str,
    fallback_input_tokens: int = 0,
) -> TokenUsage:
    """Extract :class:`TokenUsage` from a ``google-genai`` response object."""
    usage = getattr(response, "usage_metadata", None)
    if usage is None:
        return compute_usage(
            model,
            input_tokens=fallback_input_tokens,
            output_tokens=0,
        )
    in_tok = _as_int(getattr(usage, "prompt_token_count", None)) or fallback_input_tokens
    out_tok = _as_int(getattr(usage, "candidates_token_count", None))
    tot_tok = _as_int(getattr(usage, "total_token_count", None)) or (in_tok + out_tok)
    cached_tok = _as_int(getattr(usage, "cached_content_token_count", None))
    reason_tok = _as_int(getattr(usage, "thoughts_token_count", None))
    return compute_usage(
        model,
        input_tokens=in_tok,
        output_tokens=out_tok,
        total_tokens=tot_tok,
        cached_input_tokens=cached_tok,
        reasoning_tokens=reason_tok,
    )
