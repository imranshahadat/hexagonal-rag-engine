"""RAG evaluation harness (DeepEval + GEval), split into per-stage modules.

Public entry points:

- :func:`deep_evals_matric.pipeline.run_evaluation` — end-to-end runs;
- :class:`deep_evals_matric.evaluation.runner.Evaluator` — per-case stage
  pipeline (retrieval / generator / security / latency);
- :mod:`deep_evals_matric.evaluation.resilience` — judge retry, rate-limit
  and circuit-breaker policy for 429/503 provider failures;
- ``python -m deep_evals_matric.cli`` / ``python -m deep_evals_matric.run_eval``
  — command-line entry points.

If your fork keeps extra re-exports in this file, merge them with this
version — nothing else in the package imports from the package root.
"""

from __future__ import annotations

from .config import HARNESS_VERSION

__all__ = ["HARNESS_VERSION"]

__version__ = HARNESS_VERSION
