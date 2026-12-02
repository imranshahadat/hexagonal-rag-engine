# deep_evals_matric — stage-split refactor

The evaluation harness is split so that **each concern lives in its own file
and can be tested in isolation**, and the DeepEval judge calls are wrapped in
a resilience layer that stops the 429/503 rate-limit failures from ruining
runs. Pyright strict clean and pytest green (63 tests, fully offline).

## What changed

```
deep_evals_matric/
├── __init__.py            # NEW: minimal package exports (merge with yours if it had content)
├── agents.py              # unchanged
├── bootstrap.py           # unchanged
├── cli.py                 # UPDATED: new resilience + stage-selection flags
├── config.py              # unchanged
├── evaluator.py           # FACADE: re-exports Evaluator (same class object)
├── geval.py               # unchanged (GEval criteria + factories)
├── judge.py               # unchanged
├── metrics.py             # FACADE: aggregation lives here; measurement delegated
├── pipeline.py            # UPDATED: resilience knobs on PipelineOptions
├── reporter.py            # unchanged
├── results.py             # unchanged
├── run_eval.py            # unchanged
├── types.py               # unchanged
└── evaluation/            # NEW subpackage — one file per concern
    ├── base.py            #   EvalStage protocol, MetricRunResult, threshold rules
    ├── resilience.py      #   retries (exponential backoff + jitter), Retry-After,
    │                      #   RateLimiter, circuit breaker
    ├── retrieval.py       #   retrieval evaluation: evidence keywords (offline)
    │                      #   + contextual relevancy (judge)
    ├── generator.py       #   generator evaluation: answer relevancy, faithfulness,
    │                      #   correctness GEval
    ├── security.py        #   security evaluation: PII leakage + prompt injection
    ├── latency.py         #   latency evaluation (lower is better)
    └── runner.py          #   Evaluator: composes stages, preflight, circuit breaker
tests/
├── _stubs/project6_1/     # stub of the app under test (used only when the real
│                          # app is not importable — e.g. CI without src/)
└── evaluation_split/      # unit tests, one file per stage module + compat tests
```

**Backwards compatibility:** `from deep_evals_matric.evaluator import
Evaluator`, `deep_evals_matric.metrics.build_judge_metric_factories`,
`calculate_deepeval_metrics`, `aggregate_results`, `LATENCY_KEY`,
`LOWER_IS_BETTER`, `MetricRunResult`, `AsyncMeasurable`, `MetricFactory` and
everything in `geval.py` still work — `test_compat.py` locks this in. The
`Evaluator` constructor signature (`agent, judge, max_concurrency,
max_retries`) is unchanged; new keyword-only parameters are optional.

## Install into your repository

1. Copy `deep_evals_matric/evaluation/` into your package.
2. Replace `cli.py`, `pipeline.py`, `metrics.py`, `evaluator.py` and
   `__init__.py` (if your `__init__.py` had re-exports, merge them).
3. Copy `tests/evaluation_split/` (and `tests/_stubs/` if you want the tests
   to run without the application source). The suite prefers the **real**
   `project6_1` when importable and only falls back to the stub.
4. Run: `pytest tests/evaluation_split` and `pyright` (strict) — both clean.

## The 503 / rate-limit fix (evaluation/resilience.py)

Judge metrics talk to a real provider; before, every failure was retried
twice with a short linear delay, so 429/503 storms failed metrics and
dragged runs. Four mechanisms now handle it:

1. **Exponential backoff + jitter** — retries wait `backoff_base * 2^n`
   seconds (capped at `backoff_max`), with ±25% jitter so parallel cases do
   not retry in lockstep. Only *retryable* failures are retried (429, 5xx
   incl. 503, timeouts, connection errors — classified by HTTP status code,
   falling back to message markers). Auth errors and bugs fail fast.
2. **`Retry-After` honoured** — when the provider sends the header (seconds
   or HTTP-date), the wait uses it (capped at 120 s by default).
3. **Judge rate limiting** — `--judge-min-interval` spaces judge metric
   starts (e.g. `0.5` ≈ 120 calls/min) and `--judge-max-in-flight` caps
   concurrent measurements, across the whole run.
4. **Circuit breaker** — after `--circuit-breaker` (default 3) consecutive
   cases with zero judge scores, judge metrics are disabled for the rest of
   the run with one loud warning; keyword + latency scoring continue and
   remaining cases finish quickly instead of retrying into a dead endpoint.
   Set `--circuit-breaker 0` to restore always-retry behaviour.

Recommended for your provider: `--concurrency 2 --judge-min-interval 0.5`.

## Testing one slice at a time

```bash
# retrieval + latency only: NO judge, NO agent LLM generation cost
python -m deep_evals_matric.cli --stages retrieval,latency --mode retrieval

# full run with gentler provider pacing
python -m deep_evals_matric.cli --concurrency 2 --judge-min-interval 0.5 \
    --retries 4 --backoff-base 2 --circuit-breaker 3
```

In code:

```python
from deep_evals_matric.evaluation.retrieval import RetrievalStage, check_keywords
from deep_evals_matric.evaluation.generator import GeneratorStage
from deep_evals_matric.evaluation.resilience import RateLimiter, RetryPolicy
from deep_evals_matric.evaluation.runner import Evaluator

check_keywords(["The CAAC rules aviation"], ["caac"])          # pure function

evaluator = Evaluator(agent, judge=None, stage_names=("retrieval", "latency"))
# offline retrieval regression: no judge key needed
```

Each stage accepts `metric_factories=[...]` — inject fake metrics (as the
tests do) or your own custom metrics without touching stage logic. Build a
custom stage by satisfying the `EvalStage` protocol (`name`, `uses_judge`,
`judge_ready`, `async run(case, response)`, `preflight()`) and pass
`Evaluator(..., stages=[...])`.

## Notes

* `--retries` default on the CLI is now 3 (was 2); `PipelineOptions`
  defaults are unchanged unless passed.
* `judge_unavailable` semantics preserved: a judge that cannot even
  construct (e.g. missing key) is disabled after **one** warning.
* `MetricRunResult` gained a `pass_fail` dict (threshold decisions applied
  centrally in `evaluation/base.py`); the old fields are unchanged.
* `tests/_stubs/project6_1` is **not** part of the package — never install
  it; it only makes the harness tests runnable in a clean checkout.
