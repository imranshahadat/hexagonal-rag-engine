"""Fake chat adapter — deterministic offline LLM for tests and local dev.

Requires no API key and no network. The reply echoes the last user
message so tests can assert exactly what was sent.
"""

from __future__ import annotations

from ....core.config.settings import AppSettings
from ...interfaces.llm.base import BaseLLM, Message


class FakeLLM(BaseLLM):
    """Deterministic stand-in LLM: no network, no credentials, no retries."""

    PROVIDER = "fake"

    def __init__(self, settings: AppSettings | None = None) -> None:
        # Accepts (and ignores) settings so the factory can build it like
        # every other adapter.
        self._settings = settings

    async def generate(self, messages: list[Message]) -> str:
        """Return a fixed reply that echoes the last user message."""
        last_user = next(
            (m["content"] for m in reversed(messages) if m.get("role") == "user"),
            "",
        )
        return f"[fake:{self.PROVIDER}] {last_user}"
