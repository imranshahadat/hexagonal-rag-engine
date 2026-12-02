"""Evaluator facade — the per-case logic now lives in ``evaluation/``.

The evaluation was split into independently testable stage modules:

- :mod:`.evaluation.retrieval` — retrieval scoring (keywords + contextual
  relevancy);
- :mod:`.evaluation.generator` — generator scoring (answer relevancy,
  faithfulness, correctness);
- :mod:`.evaluation.security` — security guardrails (PII leakage, prompt
  injection);
- :mod:`.evaluation.latency` — latency scoring;
- :mod:`.evaluation.resilience` — judge-call retries, rate limiting and the
  circuit breaker that stops the 429/503 death spiral;
- :mod:`.evaluation.runner` — the stage-composing :class:`Evaluator`.

This module keeps the public import path stable:
``from deep_evals_matric.evaluator import Evaluator`` still works and yields
exactly the same class object as ``deep_evals_matric.evaluation.runner``.
"""

from __future__ import annotations

from .evaluation.runner import Evaluator, build_stages

__all__ = ["Evaluator", "build_stages"]
