"""LLM-backed query summarizer.

Uses the same chat adapters as the main LLM (any registered provider)
but with its own model + token cap, so a cheap "small" model can be
configured via SUMMARIZER_MODEL without touching the main LLM settings.
"""

from __future__ import annotations

from ....core.config.settings import AppSettings
from ....core.logging.setup import get_logger
from ....core.observability import resolve_prompt_template, trace_span
from ...interfaces.llm.base import BaseLLM, Message
from ...interfaces.query_summarizer.base import (
    BaseQuerySummarizer,
    SummarizedQuery,
)

# Keeps the summarizer honest: strip filler the model tends to add.
_SUMMARY_PREFIXES = ("summary:", "summarized query:", "query:", "here is")

# Hard bound on summarize attempts per request. A model that keeps
# returning over-budget replies must never be re-asked indefinitely —
# that would hang the request thread. After this many attempts the last
# reply is hard-truncated to the word budget and returned.
_MAX_SUMMARIZE_ATTEMPTS = 2


class LLMQuerySummarizer(BaseQuerySummarizer):
    """Condenses long user queries into short search queries via a small LLM."""

    def __init__(self, settings: AppSettings, llm: BaseLLM) -> None:
        self._settings = settings
        self._llm = llm
        self._log = get_logger().bind(component="query_summarizer")

    async def summarize(self, query: str) -> SummarizedQuery:
        """Return a condensed query, or the original when short or disabled.

        Errors from the small LLM never break the request: on failure the
        original query is returned with `was_summarized=False`, because a
        skipped optimization must not become an outage.
        """
        stripped = query.strip()
        if not self._settings.query_summarizer_enabled:
            return SummarizedQuery(text=stripped, was_summarized=False)

        if self._count_words(stripped) < self._settings.summarizer_min_query_words:
            # Already short — sending it to an LLM would only waste tokens.
            return SummarizedQuery(text=stripped, was_summarized=False)

        max_words = self._settings.summarizer_max_words
        base_prompt = (
            "Condense the user's question into one short, "
            "self-contained search query. Keep names, numbers and dates. "
            "Reply with the query only — no preamble."
        )
        prompt_ref = resolve_prompt_template(
            "rag_query_summarizer",
            default_template=base_prompt,
            version="local-v1",
            settings=self._settings,
        )
        async with trace_span(
            "rag.query_summarizer",
            run_type="chain",
            inputs={"query": stripped, "max_words": max_words},
            tags=["stage:query_summarizer"],
            metadata=prompt_ref.to_metadata(),
            settings=self._settings,
        ) as span:
            text = ""  # assigned on every loop pass; keeps the unbound check happy
            for attempt in range(1, _MAX_SUMMARIZE_ATTEMPTS + 1):
                try:
                    condensed = await self._llm.generate(
                        [
                            Message(
                                role="system",
                                content=(
                                    "Condense the user's question into one short, "
                                    "self-contained search query. Keep names, numbers "
                                    "and dates. "
                                    + (
                                        # Final attempt is told the budget explicitly,
                                        # since the first reply exceeded it.
                                        f"Use at most {max_words} words. " if attempt > 1 else ""
                                    )
                                    + "Reply with the query only — no preamble."
                                ),
                            ),
                            Message(role="user", content=stripped),
                        ]
                    )
                except Exception as exc:
                    self._log.warning(
                        "summarizer_fallback_to_original",
                        error=f"{type(exc).__name__}: {exc}",
                    )
                    span.set_outputs(
                        {
                            "text": stripped,
                            "was_summarized": False,
                            "fallback_error": f"{type(exc).__name__}: {exc}",
                        }
                    )
                    return SummarizedQuery(text=stripped, was_summarized=False)

                # Check the reply's full (untruncated) length first: a chatty
                # model must be re-asked — never silently re-summarized in an
                # unbounded loop — and the loop below is capped by
                # _MAX_SUMMARIZE_ATTEMPTS.
                text = self._clean(condensed, truncate=False)
                if self._count_words(text) <= max_words:
                    break
                if attempt == _MAX_SUMMARIZE_ATTEMPTS:
                    # Bounded exit: hard-truncate the last over-budget reply
                    # instead of asking the model again.
                    self._log.warning(
                        "summarizer_over_budget_truncated",
                        attempts=attempt,
                        words=self._count_words(text),
                        max_words=max_words,
                    )
                    text = self._clean(condensed)
                    break
                self._log.info("summarizer_retrying", attempt=attempt, max_words=max_words)

            if not text or text.lower() == stripped.lower():
                span.set_outputs({"text": stripped, "was_summarized": False})
                return SummarizedQuery(text=stripped, was_summarized=False)

            saved = len(stripped) - len(text)
            self._log.info(
                "query_summarized",
                original_chars=len(stripped),
                summarized_chars=len(text),
                chars_saved=saved,
            )
            span.set_outputs({"text": text, "was_summarized": True, "chars_saved": saved})
            return SummarizedQuery(text=text, was_summarized=True)

    def _clean(self, text: str, *, truncate: bool = True) -> str:
        """Strip quotes, filler prefixes and whitespace from a model reply.

        With ``truncate=False`` the reply is returned at full length so
        the caller can detect an over-budget reply and retry (bounded by
        ``_MAX_SUMMARIZE_ATTEMPTS``) instead of silently truncating.
        """
        cleaned = text.strip().strip('"').strip("'").strip()
        lowered = cleaned.lower()
        for prefix in _SUMMARY_PREFIXES:
            if lowered.startswith(prefix):
                cleaned = cleaned[len(prefix) :].lstrip(": ").strip()
                break
        # Cap the summary so a chatty model can't inflate it back.
        if truncate:
            words = cleaned.split()
            if len(words) > self._settings.summarizer_max_words:
                cleaned = " ".join(words[: self._settings.summarizer_max_words])
        return cleaned

    @staticmethod
    def _count_words(text: str) -> int:
        """Count whitespace-separated words."""
        return len(text.split())
