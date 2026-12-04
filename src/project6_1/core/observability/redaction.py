"""Secret and PII redaction helpers for LangSmith trace payloads.

Every trace payload sent to LangSmith passes through :func:`sanitize_payload`
(via both span entry/exit sanitization and LangSmith's ``Client(anonymizer=...)``
hook) so API keys, Bearer tokens, and optional PII (emails, SSNs, phone numbers,
Luhn-valid payment cards) are scrubbed before leaving the process.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from typing import Any, Final, cast

from ..security.guard import REDACTED, redact_secrets

# Dictionary keys whose values must always be masked. Checked by substring,
# EXCEPT for safe telemetry/token-accounting keys (input_tokens, max_tokens, etc.).
_SENSITIVE_KEY_MARKERS: Final[tuple[str, ...]] = (
    "api_key",
    "apikey",
    "secret",
    "password",
    "passwd",
    "authorization",
    "cookie",
    "credentials",
    "private_key",
    "access_token",
    "refresh_token",
    "auth_token",
    "bearer_token",
    "github_pat",
)

# Keys that legitimately contain the word "token" for LLM usage accounting.
_SAFE_TOKEN_METRIC_KEYS: Final[frozenset[str]] = frozenset(
    {
        "input_tokens",
        "output_tokens",
        "total_tokens",
        "cached_input_tokens",
        "cache_creation_tokens",
        "reasoning_tokens",
        "max_tokens",
        "max_output_tokens",
        "ls_max_tokens",
        "first_token_time",
        "prompt_tokens",
        "completion_tokens",
        "token_usage",
        "input_token_details",
        "output_token_details",
    }
)

_EMAIL_RE: Final[re.Pattern[str]] = re.compile(
    r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"
)
_SSN_RE: Final[re.Pattern[str]] = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_PHONE_RE: Final[re.Pattern[str]] = re.compile(
    r"(?<!\w)(?:\+?1[-.\s]?)?(?:\(\d{3}\)|\d{3})[-.\s]\d{3}[-.\s]\d{4}(?!\w)"
)
_CARD_CANDIDATE_RE: Final[re.Pattern[str]] = re.compile(r"\b(?:\d[ -]?){13,19}\b")


def _is_luhn_valid(digits: str) -> bool:
    """Return True when ``digits`` satisfies the Luhn payment-card checksum."""
    if not digits.isdigit() or not (13 <= len(digits) <= 19):
        return False
    total = 0
    for idx, ch in enumerate(reversed(digits)):
        num = ord(ch) - ord("0")
        if idx % 2 == 1:
            num *= 2
            if num > 9:
                num -= 9
        total += num
    return total % 10 == 0


def _redact_card_match(match: re.Match[str]) -> str:
    raw = match.group(0)
    digits = re.sub(r"[^0-9]", "", raw)
    return "[REDACTED_CARD]" if _is_luhn_valid(digits) else raw


def _is_sensitive_key(key: str) -> bool:
    lowered = key.lower()
    if lowered in _SAFE_TOKEN_METRIC_KEYS:
        return False
    return any(marker in lowered for marker in _SENSITIVE_KEY_MARKERS)


def redact_text(text: str, *, redact_pii: bool = True) -> str:
    """Scrub secret credentials and (optionally) PII from free text."""
    cleaned = redact_secrets(text)
    if not redact_pii:
        return cleaned
    cleaned = _EMAIL_RE.sub("[REDACTED_EMAIL]", cleaned)
    cleaned = _SSN_RE.sub("[REDACTED_SSN]", cleaned)
    cleaned = _CARD_CANDIDATE_RE.sub(_redact_card_match, cleaned)
    cleaned = _PHONE_RE.sub("[REDACTED_PHONE]", cleaned)
    return cleaned


def sanitize_payload(
    value: Any,
    *,
    redact_pii: bool = True,
    max_depth: int = 12,
) -> Any:
    """Recursively copy and sanitize nested dicts/lists/strings for tracing."""
    if max_depth <= 0:
        return "[TRUNCATED]"
    if isinstance(value, str):
        return redact_text(value, redact_pii=redact_pii)
    if isinstance(value, Mapping):
        mapping = cast("Mapping[Any, Any]", value)
        sanitized: dict[str, Any] = {}
        for raw_key, raw_val in mapping.items():
            key = str(raw_key)
            if _is_sensitive_key(key):
                sanitized[key] = REDACTED
            else:
                sanitized[key] = sanitize_payload(
                    raw_val,
                    redact_pii=redact_pii,
                    max_depth=max_depth - 1,
                )
        return sanitized
    if isinstance(value, list):
        items = cast("list[Any]", value)
        return [
            sanitize_payload(item, redact_pii=redact_pii, max_depth=max_depth - 1) for item in items
        ]
    if isinstance(value, tuple):
        tuple_items = cast("tuple[Any, ...]", value)
        return [
            sanitize_payload(item, redact_pii=redact_pii, max_depth=max_depth - 1)
            for item in tuple_items
        ]
    return value


def build_langsmith_anonymizer(
    *,
    redact_pii: bool = True,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Return a LangSmith ``Client(anonymizer=...)`` callback."""

    def _anonymize(data: dict[str, Any]) -> dict[str, Any]:
        result = sanitize_payload(data, redact_pii=redact_pii)
        return cast("dict[str, Any]", result) if isinstance(result, dict) else {"value": result}

    return _anonymize
