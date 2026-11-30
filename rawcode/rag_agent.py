#!/usr/bin/env python3
"""RAG agent wrapper for evaluation — the "ask() -> dict" contract.

This module wires the *same* pipeline components as ``scripts/chat.py``
(query summarizer → embed → semantic cache → Qdrant search → reranker →
LLM answer), but instead of rendering a terminal string it returns a
plain dictionary with everything the eval framework needs:

    {
      "input_query": str,            # the original question
      "actual_answer": str,          # final LLM answer ("" in retrieval mode)
      "context": [str, ...],         # retrieved chunks, final ranked order
      "context_metadata": [dict],    # id / score / source / page / kind per chunk
      "latency_ms": float,           # wall-clock time of the whole turn
      "latency_breakdown": dict,     # per-stage timings in ms (best effort)
      "error": str | None,
    }

Differences from the interactive CLI (all deliberate for benchmarking):
  * single-turn: chat history is never used, every question is independent;
  * the semantic cache is OFF by default (a cache hit would return a stale
    answer and make latency numbers meaningless) — pass use_cache=True to
    re-enable;
  * ``mode="retrieval"`` stops after ranking and skips the LLM entirely,
    which matches the dataset's scoring_mode "retrieval_only (no
    generation) — PASS if a chunk containing ALL expected_evidence_keywords
    appears in top-k". Set top_k to your production value so the keyword
    scorer sees exactly what the generator would see.

The business logic is untouched: components are imported from the repo's
composition root (providers.py) and infrastructure factories exactly like
RagChat does. If you change the pipeline in scripts/chat.py, mirror the
change here.

Usage (from anywhere):
    python eval_runner.py --repo-root /path/to/llm_fabric_errors \
        --agent rag_agent.RagAgent --mode retrieval --top-k 4
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any


def _find_repo_root(explicit: str | None) -> Path | None:
    """Locate the llm_fabric_errors repo root (the dir containing src/project6_1).

    Resolution order: the explicit argument, the RAG_REPO_ROOT environment
    variable, then walking up from this file and from the working directory
    (which finds the repo whenever the evals folder lives inside it).
    """
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit).expanduser().resolve())
    import os

    env_root = os.environ.get("RAG_REPO_ROOT")
    if env_root:
        candidates.append(Path(env_root).expanduser().resolve())
    if __package__:  # imported as part of a package — unlikely for evals
        candidates.extend(Path(__file__).resolve().parents)
    else:
        candidates.extend([Path(__file__).resolve().parent, *Path(__file__).resolve().parents])
        candidates.extend([Path.cwd(), *Path.cwd().parents])
    for candidate in candidates:
        if (candidate / "src" / "project6_1" / "__init__.py").is_file():
            return candidate
    return None


class RagAgent:
    """Run one full RAG turn per question and return eval-ready data.

    Parameters mirror the knobs in scripts/chat.py:
      repo_root   path to llm_fabric_errors (auto-detected when omitted)
      top_k       chunks passed to the LLM after reranking   (chat.py _TOP_K)
      fetch_k     chunks fetched from Qdrant before reranking (chat.py _FETCH_K)
      mode        "full" (retrieve + generate) or "retrieval" (retrieve only)
      use_cache   semantic cache on/off (default False — see module docstring)
      use_history multi-turn history on/off (default False — evals are single-turn)
    """

    def __init__(
        self,
        repo_root: str | Path | None = None,
        top_k: int = 4,
        fetch_k: int = 20,
        mode: str = "full",
        use_cache: bool = False,
        use_history: bool = False,
    ) -> None:
        root = _find_repo_root(str(repo_root) if repo_root else None)
        if root is None:
            raise RuntimeError(
                "Could not locate the llm_fabric_errors repo. Pass --repo-root "
                "(the directory that contains src/project6_1) or set RAG_REPO_ROOT."
            )
        if str(root / "src") not in sys.path:
            sys.path.insert(0, str(root / "src"))
        self.repo_root: Path = root
        self.top_k = max(1, int(top_k))
        self.fetch_k = max(self.top_k, int(fetch_k))
        self.mode = mode
        self.use_cache = use_cache
        self.use_history = use_history
        self._history: list[Any] = []

        # Import the repo exactly like scripts/chat.py does.
        from project6_1.core.config.settings import get_settings
        from project6_1.core.dependency.providers import (
            get_llm,
            get_query_summarizer,
            get_semantic_cache,
        )
        from project6_1.domains.infrastructure.embed.factory import build_embed
        from project6_1.domains.infrastructure.vector_store.factory import build_vector_store
        from project6_1.domains.interfaces.vector_store.base import BaseVectorStore  # noqa: F401

        self.settings = get_settings()
        self.llm = get_llm()
        self.embed = build_embed(self.settings)
        self.vector_store: Any = build_vector_store(self.settings)
        self.summarizer = get_query_summarizer()
        self.cache = get_semantic_cache() if self.use_cache else None
        self.reranker = self._build_reranker_optional()

    def _build_reranker_optional(self) -> Any:
        """Build the reranker, or None when it is disabled or not installed."""
        try:
            from project6_1.domains.infrastructure.reranker.factory import build_reranker

            return build_reranker(self.settings)
        except Exception:
            return None

    # ---- one full RAG turn ---------------------------------------------------

    async def ask(self, question: str) -> dict[str, Any]:
        """Run the RAG pipeline for one question and return the eval dict."""
        started = time.perf_counter()
        breakdown: dict[str, float] = {}
        context: list[str] = []
        context_metadata: list[dict[str, Any]] = []
        answer = ""
        error: str | None = None

        try:
            # 1) optional query summarizer (falls back to original on any failure)
            effective = question
            if self.settings.query_summarizer_enabled:
                t0 = time.perf_counter()
                summarized = await self.summarizer.summarize(question)
                effective = summarized["text"]
                breakdown["summarizer_ms"] = round((time.perf_counter() - t0) * 1000, 2)

            # 2) embed the (possibly condensed) query
            t0 = time.perf_counter()
            query_embedding = await self.embed.generate_embedding({"text": effective})
            breakdown["embed_ms"] = round((time.perf_counter() - t0) * 1000, 2)

            # 3) semantic cache — enabled only when the caller opts in
            if self.use_cache and self.cache is not None:
                hit = await self.cache.lookup(query_embedding, scope="eval")
                if hit is not None:
                    answer = str(hit["answer"])
                    breakdown["cache_lookup_ms"] = round(
                        (time.perf_counter() - t0) * 1000, 2
                    )
                    return self._result(
                        question, answer, [], [], started, breakdown, None
                    )

            # 4) vector search
            t0 = time.perf_counter()
            search_query = {
                "query_embedding": query_embedding,
                "top_k": self.fetch_k,
                "filter": None,
            }
            results = await self.vector_store.search(search_query)
            breakdown["search_ms"] = round((time.perf_counter() - t0) * 1000, 2)

            if not results:
                if self.mode == "full":
                    from project6_1.domains.interfaces.llm.base import Message

                    t0 = time.perf_counter()
                    no_evidence_msg = (
                        "You are a helpful assistant. The knowledge base has no "
                        "relevant documents for this question; say so briefly."
                    )
                    answer = await self.llm.generate(
                        [
                            Message(role="system", content=no_evidence_msg),
                            Message(role="user", content=question),
                        ]
                    )
                    breakdown["llm_ms"] = round((time.perf_counter() - t0) * 1000, 2)
                return self._result(
                    question, answer, [], [], started, breakdown, None
                )

            # 5) optional rerank — keep the best top_k chunks (same as chat.py)
            t0 = time.perf_counter()
            if self.reranker is not None:
                try:
                    reranked = await self.reranker.rerank(
                        {"query": effective, "documents": [r["text"] for r in results]},
                        top_k=self.top_k,
                    )
                    results = [
                        results[r["index"]]
                        for r in reranked
                        if r["index"] < len(results)
                    ][: self.top_k]
                except Exception:
                    results = results[: self.top_k]
            else:
                results = results[: self.top_k]
            breakdown["rerank_ms"] = round((time.perf_counter() - t0) * 1000, 2)

            context = [r["text"] for r in results]
            context_metadata = [
                {
                    "id": r.get("id"),
                    "score": r.get("score"),
                    "source": r.get("metadata", {}).get("source"),
                    "page": r.get("metadata", {}).get("page"),
                    "kind": r.get("metadata", {}).get("kind"),
                }
                for r in results
            ]

            # 6) answer with the LLM, grounded in the retrieved chunks
            if self.mode == "full":
                t0 = time.perf_counter()
                from project6_1.domains.interfaces.llm.base import Message

                joined = "\n\n---\n\n".join(
                    f"[{i + 1}] ({self._source_label(m)})\n{t}"
                    for i, (t, m) in enumerate(zip(context, context_metadata))
                )
                system = (
                    "Answer the user's question using ONLY the context below. "
                    "Cite sources like [1], [2] when you use them. If the context "
                    "does not contain the answer, say so plainly.\n\n"
                    f"Context:\n{joined}"
                )
                messages: list[Any] = [
                    Message(role="system", content=system),
                    *self._history[-8:],
                    Message(role="user", content=question),
                ]
                answer = await self.llm.generate(messages)
                breakdown["llm_ms"] = round((time.perf_counter() - t0) * 1000, 2)

                if self.use_cache and self.cache is not None:
                    try:
                        await self.cache.store(
                            query=question,
                            answer=answer,
                            embedding=query_embedding,
                            scope="eval",
                        )
                    except Exception:
                        pass  # cache write failures must not fail the eval

                if self.use_history:
                    self._history.append(Message(role="user", content=question))
                    self._history.append(Message(role="assistant", content=answer))

        except Exception as exc:  # keep the runner alive; the error is recorded
            error = f"{type(exc).__name__}: {exc}"

        return self._result(
            question, answer, context, context_metadata, started, breakdown, error
        )

    # ---- helpers -------------------------------------------------------------

    @staticmethod
    def _source_label(metadata: dict[str, Any]) -> str:
        """Short human label for a chunk's origin, e.g. ``report.pdf p.2``."""
        parts = [str(metadata.get("source") or "?")]
        if metadata.get("page") is not None:
            parts.append(f"p.{metadata['page']}")
        if metadata.get("kind"):
            parts.append(str(metadata["kind"]))
        return " ".join(parts)

    @staticmethod
    def _result(
        question: str,
        answer: str,
        context: list[str],
        context_metadata: list[dict[str, Any]],
        started: float,
        breakdown: dict[str, float],
        error: str | None,
    ) -> dict[str, Any]:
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
        """Configuration summary merged into each results.jsonl record."""
        return {
            "agent": type(self).__name__,
            "mode": self.mode,
            "top_k": self.top_k,
            "fetch_k": self.fetch_k,
            "use_cache": self.use_cache,
            "use_history": self.use_history,
            "repo_root": str(self.repo_root),
            "llm_provider": getattr(getattr(self.settings, "llm_provider", None), "value", None),
            "llm_model": getattr(self.settings, "llm_model", None),
            "embed_provider": getattr(
                getattr(self.settings, "embed_provider", None), "value", None
            ),
            "vector_store": getattr(self.settings, "vector_store_provider", None),
            "qdrant_collection": getattr(self.settings, "qdrant_collection_name", None),
            "reranker": type(self.reranker).__name__ if self.reranker else None,
            "summarizer_enabled": bool(
                getattr(self.settings, "query_summarizer_enabled", False)
            ),
        }
