"""Structured logging setup using structlog (JSON for production, colored console for dev).

Includes a redaction processor: values bound under sensitive keys
(``api_key``, ``token``, ``secret``, ...) and secret-shaped substrings
inside messages (``sk-...`` keys, ``Bearer`` tokens) are replaced with
``[REDACTED]`` before any renderer sees them, so API keys and other
credentials can never leak into logs.
"""

from __future__ import annotations

import logging
import re
import sys
from collections.abc import MutableMapping
from typing import Any

import structlog

_LOGGER_NAME = "project6_1.llm"
_CONFIGURED = False

# Event-dict keys whose entire value must be redacted. Matched as
# substrings so compound keys (openai_api_key, auth_token) are covered.
_SENSITIVE_KEY_MARKERS = (
    "api_key",
    "apikey",
    "token",
    "secret",
    "password",
    "authorization",
    "credentials",
    "private_key",
)

# Secret-shaped substrings inside free-text values (error messages etc.).
_REDACT_PATTERNS = (
    re.compile(r"sk-or-v1-[A-Za-z0-9\-_]{8,}"),  # OpenRouter keys
    re.compile(r"sk-[A-Za-z0-9\-_]{16,}"),  # OpenAI-style keys
    re.compile(r"AKIA[0-9A-Z]{16}"),  # AWS access key ids
    re.compile(r"(?i)bearer\s+[A-Za-z0-9\-._~+/]+=*"),  # Bearer tokens
    re.compile(r"(?i)api[_-]?key[\"'=:\s]+[A-Za-z0-9\-_]{8,}"),  # key=... in messages
    re.compile(r"lsv2_(?:pt|sk)_[A-Za-z0-9_]{16,}"),  # LangSmith API keys (v2)
    re.compile(r"ls__[A-Za-z0-9]{16,}"),  # LangSmith legacy API keys
)

_REDACTED = "[REDACTED]"


def redact_sensitive(
    logger: Any,
    method_name: str,
    event_dict: MutableMapping[str, Any],
) -> MutableMapping[str, Any]:
    """Structlog processor: redact secrets from keys and string values.

    The event dict is ``structlog.types.EventDict`` (a MutableMapping, not
    a dict) so this function is assignable to ``structlog.Processor``.
    """
    for key, value in list(event_dict.items()):
        if any(marker in key.lower() for marker in _SENSITIVE_KEY_MARKERS):
            event_dict[key] = _REDACTED
        elif isinstance(value, str) and key not in ("error_type",):
            redacted = value
            for pattern in _REDACT_PATTERNS:
                redacted = pattern.sub(_REDACTED, redacted)
            event_dict[key] = redacted
    return event_dict


def configure_logging(
    *,
    level: str = "INFO",
    json_renderer: bool = True,
    stream: Any = None,
) -> None:
    """Configure structlog once per process with JSON or console formatting."""
    global _CONFIGURED
    if _CONFIGURED:
        return
    _CONFIGURED = True  # pyright: ignore[reportConstantRedefinition]

    logging.basicConfig(
        stream=stream or sys.stderr,
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(message)s",
        force=True,
    )

    renderer: Any
    if json_renderer:
        renderer = structlog.processors.JSONRenderer()
    else:
        renderer = structlog.dev.ConsoleRenderer()

    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            redact_sensitive,
            renderer,
        ],
        wrapper_class=structlog.make_filtering_bound_logger(
            getattr(logging, level.upper(), logging.INFO)
        ),
        logger_factory=structlog.PrintLoggerFactory(file=stream or sys.stderr),
        cache_logger_on_first_use=True,
    )


def get_logger(name: str = _LOGGER_NAME) -> Any:
    """Return a bound structlog logger, auto-configuring logging if not yet set up."""
    if not _CONFIGURED:
        configure_logging()
    return structlog.get_logger(name).bind()


def reset_logging_for_tests() -> None:
    """Reset the setup flag so tests can reconfigure logging cleanly."""
    global _CONFIGURED
    _CONFIGURED = False  # pyright: ignore[reportConstantRedefinition]
