#!/usr/bin/env python3
"""Standalone stub RAG agent for offline smoke tests of the eval framework.

Implements the exact same ``ask(question) -> dict`` contract as
``rag_agent.RagAgent`` but needs **no** repo checkout, no Qdrant, no Redis
and no API keys. Use it to validate the eval tooling itself:

    python eval_runner.py --agent stub_agent.StubRagAgent --mode full

It is NOT a real evaluator of your pipeline: retrieval is a deterministic
bag-of-words scorer over a tiny in-memory corpus built from the dataset's
own ground truths plus distractor chunks, and the "LLM" echoes the top
chunks. Scores produced against this agent only prove the plumbing works.

The corpus covers the UN CAAC Afghanistan dataset's evidence keywords so
most retrieval-keyword cases pass — which makes the stub useful for
verifying that the scorer *can* award passes, and that the negative
control (E23, playgrounds) correctly fails.
"""

from __future__ import annotations

import re
import time
from typing import Any

# Minimal in-memory corpus: (source, page, text). Each evidence chunk packs
# one dataset case's keyword set; distractors add near-misses and noise.
_CORPUS: list[dict[str, Any]] = [
    {"source": "S_2026_728.pdf", "page": 2, "text": (
        "Report of the Secretary-General on children and armed conflict in "
        "Afghanistan (S/2026/728). The present report covers the reporting "
        "period from 1 January 2023 to 31 December 2025."
    )},
    {"source": "S_2026_728.pdf", "page": 3, "text": (
        "In total, 4,582 grave violations against children were verified in "
        "Afghanistan during the reporting period, a 38 per cent decrease "
        "compared with the previous reporting period."
    )},
    {"source": "S_2026_728.pdf", "page": 3, "text": (
        "Denial of humanitarian access remained the most frequently reported "
        "grave violation, with 2,241 incidents verified, a 189 per cent "
        "increase compared with the previous reporting period."
    )},
    {"source": "S_2026_728.pdf", "page": 4, "text": (
        "A total of 1,415 children were killed and maimed: 446 children were "
        "killed and 969 children were maimed. Among the victims of killing "
        "and maiming, 1,094 boys and 321 girls were recorded."
    )},
    {"source": "S_2026_728.pdf", "page": 5, "text": (
        "The United Nations verified 557 cases of recruitment and use of "
        "children, an 81 per cent increase compared with the previous "
        "reporting cycle. The youngest verified child recruit was 12 years "
        "old. All 557 cases were attributed to the Taliban."
    )},
    {"source": "S_2026_728.pdf", "page": 6, "text": (
        "The report documents 163 attacks on schools and 175 attacks on "
        "hospitals during the reporting period."
    )},
    {"source": "S_2026_728.pdf", "page": 6, "text": (
        "A total of 7 children were verified as abducted during the "
        "reporting period: 5 girls and 2 boys."
    )},
    {"source": "S_2026_728.pdf", "page": 1, "text": (
        "Vanessa Frazier, Special Representative of the Secretary-General "
        "for Children and Armed Conflict, warned of the danger posed by "
        "unexploded ordnance left over from decades of conflict."
    )},
    {"source": "S_2026_728.pdf", "page": 7, "text": (
        "Cross-border hostilities between Afghanistan and Pakistan, "
        "including shelling and airspace violations, intensified during the "
        "reporting period."
    )},
    {"source": "S_2026_728.pdf", "page": 4, "text": (
        "Explosive ordnance, including explosive remnants of war and "
        "improvised explosive devices, remained the leading cause of child "
        "casualties, accounting for the majority of deaths and injuries."
    )},
    # Distractor: the previous report (exact Q7 distractor document).
    {"source": "S_2023_893.pdf", "page": 1, "text": (
        "The previous report of the Secretary-General on children and armed "
        "conflict in Afghanistan, document S/2023/893, covered the "
        "reporting period from 1 January 2021 to 31 December 2022."
    )},
    # Noise / near-miss distractors.
    {"source": "municipality_news.pdf", "page": 1, "text": (
        "The municipality announced that 12 new playgrounds were built in "
        "Kabul city parks this year, with benches, trees and safe walkways "
        "for families."
    )},
    {"source": "regional_weather.pdf", "page": 1, "text": (
        "Afghanistan experienced a severe drought in 2024, with rainfall "
        "far below seasonal averages across most provinces."
    )},
    {"source": "economy_brief.pdf", "page": 2, "text": (
        "The economy contracted sharply and unemployment rose, with many "
        "households reporting reduced access to food and services."
    )},
    {"source": "other_report.pdf", "page": 9, "text": (
        "Grave violations against children were also verified in other "
        "situations of concern, though the figures are not comparable "
        "across contexts."
    )},
]

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> set[str]:
    return set(_TOKEN_RE.findall(text.lower()))


class StubRagAgent:
    """Deterministic offline agent with the eval contract. No network, no keys."""

    def __init__(
        self,
        top_k: int = 4,
        fetch_k: int = 20,
        mode: str = "full",
        use_cache: bool = False,
        use_history: bool = False,
        repo_root: str | None = None,
    ) -> None:
        self.top_k = max(1, int(top_k))
        self.fetch_k = max(self.top_k, int(fetch_k))
        self.mode = mode
        self.use_cache = use_cache
        self.use_history = use_history
        self._history: list[dict[str, str]] = []

    async def ask(self, question: str) -> dict[str, Any]:
        started = time.perf_counter()
        q_tokens = _tokens(question)

        # Retrieval: bag-of-words overlap, numbers weighted double.
        scored: list[tuple[float, int]] = []
        for idx, doc in enumerate(_CORPUS):
            c_tokens = _tokens(doc["text"])
            overlap = len(q_tokens & c_tokens)
            overlap += len([t for t in q_tokens & c_tokens if t.isdigit()])
            scored.append((float(overlap), idx))
        scored.sort(key=lambda pair: (-pair[0], pair[1]))
        top = [pair for pair in scored[: self.fetch_k] if pair[0] > 0][: self.top_k]

        results = [_CORPUS[idx] for _, idx in top]
        context = [r["text"] for r in results]
        context_metadata = [
            {
                "id": f"stub-{r['source']}-{r['page']}",
                "score": round(score, 3),
                "source": r["source"],
                "page": r["page"],
                "kind": "text",
            }
            for score, r in zip([s for s, _ in top], results)
        ]

        answer = ""
        breakdown: dict[str, float] = {"retrieval_ms": round((time.perf_counter() - started) * 1000, 2)}
        error = None
        if self.mode == "full":
            t0 = time.perf_counter()
            if not context:
                answer = "I could not find relevant documents for this question."
            else:
                joined = " | ".join(context[:2])
                answer = f"Based on the retrieved context: {joined}"
            breakdown["generate_ms"] = round((time.perf_counter() - t0) * 1000, 2)
            if self.use_history:
                self._history.append({"role": "user", "content": question})
                self._history.append({"role": "assistant", "content": answer})

        return {
            "input_query": question,
            "actual_answer": answer,
            "context": context,
            "context_metadata": context_metadata,
            "latency_ms": round((time.perf_counter() - started) * 1000, 2),
            "latency_breakdown": breakdown,
            "error": error,
        }

    def describe(self) -> dict[str, Any]:
        return {
            "agent": type(self).__name__,
            "mode": self.mode,
            "top_k": self.top_k,
            "fetch_k": self.fetch_k,
            "use_cache": self.use_cache,
            "use_history": self.use_history,
            "repo_root": None,
            "llm_provider": "stub",
            "llm_model": "stub-echo",
            "embed_provider": "stub",
            "vector_store": "in-memory",
            "qdrant_collection": None,
            "reranker": None,
            "summarizer_enabled": False,
        }
