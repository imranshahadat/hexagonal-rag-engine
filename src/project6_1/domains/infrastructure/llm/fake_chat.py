"""Fake chat adapter — deterministic offline LLM for tests and local dev.

Requires no API key and no network. The reply echoes the last user
message so tests can assert exactly what was sent.
"""

from __future__ import annotations

from ....core.config.settings import AppSettings
from ....core.observability import compute_usage, estimate_text_tokens, trace_span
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
        async with trace_span(
            "llm.fake.generate",
            run_type="llm",
            inputs={"messages": [dict(m) for m in messages]},
            tags=["provider:fake", "model:fake"],
            metadata={"ls_model_name": "fake", "ls_provider": self.PROVIDER},
            settings=self._settings,
        ) as span:
            last_user = next(
                (m["content"] for m in reversed(messages) if m.get("role") == "user"),
                "",
            )
            reply = f"[fake:{self.PROVIDER}] {last_user}"
            prompt_text = "\n".join(str(m.get("content", "")) for m in messages)
            usage = compute_usage(
                "fake",
                input_tokens=estimate_text_tokens(prompt_text),
                output_tokens=estimate_text_tokens(reply),
            )
            span.record_llm_usage(
                usage,
                model_name="fake",
                provider=self.PROVIDER,
                hyperparameters={"ls_temperature": 0.0},
            )
            span.set_outputs({"content": reply})
            return reply
