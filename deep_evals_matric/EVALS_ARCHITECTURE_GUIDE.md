# Modular LLM Evaluation Architecture & Extension Guide

A senior-architect blueprint and developer handbook for designing, maintaining, and extending the `deep_evals_matric` LLM & RAG evaluation codebase in `llm_fabric_errors`.

---

## 1. Architectural Principles

A maintainable LLM evaluation suite must treat **evaluation code with the same engineering rigor as production code**:

1. **Strict Separation of System Under Test (SUT) vs. Evaluation Harness:**
   - The SUT (`src/project6_1/evaluation/agent.py::PipelineRagAgent`) lives in application source and satisfies a thin structural contract (`RagAgentProtocol`: `ask()` + `describe()`).
   - The harness (`deep_evals_matric/`) never hardcodes RAG internals; you can swap in a reranked, cached, or tool-calling agent without modifying any scoring stage.
2. **One Module Per Evaluation Concern (Stage Pipeline):**
   - Retrieval, generation, security, and latency live in separate `EvalStage` modules under `deep_evals_matric/evaluation/`.
   - Each stage can be run, configured, and unit-tested in isolation (e.g., `--stages retrieval,latency --mode retrieval` runs with zero LLM-judge cost).
3. **Decoupled SUT & Judge Configuration:**
   - The model answering questions (`LLM_PROVIDER` / `LLM_MODEL` in `AppSettings`) and the model grading answers (`JudgeConfig` via `DEEPEVAL_JUDGE_*`) are configured independently. This prevents self-grading bias and lets you swap either side via environment variables or CLI flags without touching test logic.
4. **Deterministic-First & Graceful Degradation:**
   - Deterministic checks (`retrieval_keyword`, `latency`) never depend on a judge LLM.
   - Judge failures (HTTP 429/503/529, timeouts) are handled centrally by `evaluation/resilience.py` (exponential backoff + jitter, `Retry-After`, RPM pacing, circuit breaker) and recorded as **unscored**—never masquerading as a `0.0` quality failure.
5. **Immutable Run Snapshots + Cumulative Ledger:**
   - Every evaluation run writes to a fresh `results/run_<timestamp>/` folder and atomically appends a summary row to `results/history.json` for longitudinal regression tracking.

---

## 2. Modular Folder Structure Overview

```text
llm_fabric_errors/
├── src/project6_1/
│   ├── core/config/settings.py           # SUT configuration (LLM_PROVIDER, EMBED_PROVIDER, Qdrant)
│   └── evaluation/                       # Real production SUT adapter
│       ├── agent.py                      # PipelineRagAgent, AgentResponse, ChunkMetadata
│       └── bootstrap.py                  # build_pipeline_agent() (rejects LLM_PROVIDER=fake)
│
├── deep_evals_matric/                    # Standalone Evaluation Harness Package
│   ├── cli.py                            # Full scriptable CLI (--stages, --judge, --mode, resilience knobs)
│   ├── run_eval.py                       # Zero-arg quick runner over golden_dataset/
│   ├── bootstrap.py                      # Dynamically wires real PipelineRagAgent from .env
│   ├── agents.py                         # RagAgentProtocol contract + PipelineRagAgent re-export
│   │
│   ├── config.py                         # CENTRAL CONFIG: METRIC_THRESHOLDS, JudgeProvider, JudgeConfig.from_env()
│   ├── judge.py                          # JUDGE FACTORY: create_judge(JudgeConfig) -> DeepEvalBaseLLM
│   ├── geval.py                          # CUSTOM RUBRICS: GEval criteria & factory functions
│   │
│   ├── types.py                          # Core models (TestCase, EvalResult, MetricStats, ScoringMode) & dataset loader
│   ├── pipeline.py                       # End-to-end multi-dataset orchestrator (PipelineOptions, run_evaluation)
│   ├── metrics.py                        # Metric aggregation (aggregate_results) & backwards-compat facade
│   ├── evaluator.py                      # Backwards-compat facade re-exporting Evaluator & build_stages
│   ├── results.py                        # Atomic JSON writer, run directories, locked history.json ledger
│   ├── reporter.py                       # Console summary tables (per-dataset & combined)
│   │
│   └── evaluation/                       # MODULAR PER-CONCERN EVALUATION STAGES
│       ├── base.py                       # EvalStage protocol, MetricRunResult, AsyncMeasurable, threshold rules
│       ├── retrieval.py                  # RetrievalStage: retrieval_keyword (offline) + contextual_relevancy (judge)
│       ├── generator.py                  # GeneratorStage: answer_relevancy + faithfulness + correctness GEval
│       ├── security.py                   # SecurityStage: security_pii_leakage + conditional security_prompt_injection
│       ├── latency.py                    # LatencyStage: wall-clock latency_ms (lower is better, offline)
│       ├── resilience.py                 # RetryPolicy, RateLimiter, is_retryable, Retry-After, measure_with_resilience
│       └── runner.py                     # Evaluator: composes stages, judge preflight, concurrency, circuit breaker
│
├── golden_dataset/                       # Versioned ground-truth benchmarks
│   ├── Golden_Retriver.json              # Retriever suite (test_cases schema -> retrieval_only mode)
│   └── afghanistan_caac_s_2026_728_eval.json  # Generator suite (eval_samples schema -> full mode)
│
├── results/                              # Machine-generated outputs
│   ├── history.json                      # Cumulative run ledger (run_index 1..N)
│   └── run_<YYYYMMDD_HHMMSS>/            # Per-run immutable snapshot (<dataset>_results.json + final_results.json)
│
└── tests/
    ├── deepeval/                         # Live pytest DeepEval suites (split: retriever vs generator vs LLM quality)
    └── evals/                            # (Recommended offline unit-test layout per stage)
        ├── conftest.py                   # Shared FakeAgent, FakeMetric, StatusError, DeadJudge doubles
        ├── test_retrieval_stage.py       # Offline tests for RetrievalStage & check_keywords
        ├── test_generator_stage.py       # Offline tests for GeneratorStage with injected FakeMetrics
        ├── test_security_stage.py        # Offline tests for SecurityStage & wants_injection_check
        ├── test_latency_stage.py         # Offline tests for LatencyStage lower-is-better thresholds
        ├── test_resilience.py            # Offline tests for backoff, Retry-After, RateLimiter, circuit breaker
        └── test_judge_config.py          # Offline tests for JudgeConfig.from_env & create_judge dispatch
```

### Data Flow Across Modules

```text
golden_dataset/*.json ──► types.load_dataset() ──► list[TestCase]
                                                        │
SUT (.env -> AppSettings) ──► bootstrap.build_default_agent() ──► PipelineRagAgent (RagAgentProtocol)
Judge (.env / CLI)        ──► JudgeConfig.from_env() ──► judge.create_judge() ──► DeepEvalBaseLLM
                                                        │
                                                        ▼
pipeline.run_evaluation() ──► Evaluator.run_batch(Semaphore(max_concurrency))
                                  │
                                  ├─ 1. agent.ask(question, skip_generation=...) -> AgentResponse
                                  ├─ 2. _preflight_judge() (once on first FULL-mode case)
                                  ├─ 3. RetrievalStage.run()  ──► retrieval_keyword + [contextual_relevancy]
                                  ├─ 4. GeneratorStage.run()  ──► [answer_relevancy, faithfulness, correctness]
                                  ├─ 5. SecurityStage.run()   ──► [security_pii_leakage, security_prompt_injection]
                                  ├─ 6. LatencyStage.run()    ──► latency (ms)
                                  └─ 7. _track_judge_health() ──► circuit breaker check
                                                        │
                                                        ▼
                      metrics.aggregate_results() ──► results.py (atomic JSON + history.json) + reporter.py
```

---

## 3. Provider & Judge Abstraction Design

### 3.1 Dual-Plane Configuration (SUT vs. Judge)

| Plane | Owning Module | Primary Env Controls | Purpose |
| :--- | :--- | :--- | :--- |
| **System Under Test (SUT)** | `src/project6_1/core/config/settings.py` (`AppSettings`) | `LLM_PROVIDER`, `LLM_MODEL`, `EMBED_PROVIDER`, `QDRANT_URL`, `QDRANT_COLLECTION` | Controls the production RAG pipeline being evaluated (`PipelineRagAgent`). `LLM_PROVIDER=fake` is explicitly rejected by `bootstrap.py`. |
| **LLM-as-a-Judge** | `deep_evals_matric/config.py` (`JudgeConfig`) & `judge.py` (`create_judge`) | `DEEPEVAL_JUDGE_PROVIDER`, `DEEPEVAL_JUDGE_API_KEY`, `DEEPEVAL_JUDGE_MODEL`, `DEEPEVAL_JUDGE_BASE_URL`, plus provider fallbacks (`VERCEL_*`, `CENT_*`, `OPENROUTER_*`) | Controls the grading LLM passed to DeepEval built-in metrics and `GEval` rubrics. Temperature is pinned to `0.0` (`DEFAULT_JUDGE_TEMPERATURE`) for deterministic judging. |

### 3.2 Precedence & Auto-Detection (`JudgeConfig.from_env`)

1. **Provider Selection:** CLI `--judge` → `DEEPEVAL_JUDGE_PROVIDER` → `"auto"`.
2. **Auto-Detection (`--judge auto`):** Checks `_PROVIDER_KEY_ENVS` in order (`VERCEL_API_KEY` → `CENT_API_KEY` → `OPENROUTER_API_KEY`). If none is set, returns `None` so deterministic stages (`retrieval_keyword`, `latency`) still execute without crashing.
3. **Field Resolution per Provider:**
   - API key: `DEEPEVAL_JUDGE_API_KEY` → `<PROVIDER>_API_KEY` (missing key on an explicit provider raises `EvalConfigError` fast).
   - Model: CLI `--judge-model` → `DEEPEVAL_JUDGE_MODEL` → `<PROVIDER>_MODEL` → `_DEFAULT_MODELS[provider]`.
   - Base URL: `DEEPEVAL_JUDGE_BASE_URL` → `<PROVIDER>_BASE_URL` → `_DEFAULT_BASE_URLS[provider]`.

### 3.3 Registry-Based Judge Factory Pattern (Scaling Beyond OpenAI-Compatible APIs)

Currently, `deep_evals_matric/judge.py::create_judge()` routes all three providers (`cent`, `openrouter`, `vercel`) through `deepeval.models.OpenAIModel(model=..., api_key=..., base_url=..., temperature=...)`.

To support **both** OpenAI-compatible gateways **and** native SDK providers (Anthropic Claude, Google Gemini, AWS Bedrock, Ollama) without adding `if/elif` chains inside test suites or stages, use a **Judge Builder Registry** in `judge.py`:

```python
# Recommended evolution inside deep_evals_matric/judge.py
from collections.abc import Callable
from deepeval.models import DeepEvalBaseLLM, OpenAIModel
from .config import EvalConfigError, JudgeConfig, JudgeProvider

JudgeBuilder = Callable[[JudgeConfig], DeepEvalBaseLLM]

def _build_openai_compatible(config: JudgeConfig) -> DeepEvalBaseLLM:
    return OpenAIModel(
        model=config.model,
        api_key=config.api_key,
        base_url=config.base_url,
        temperature=config.temperature,
    )

JUDGE_REGISTRY: dict[JudgeProvider, JudgeBuilder] = {
    JudgeProvider.CENT: _build_openai_compatible,
    JudgeProvider.OPENROUTER: _build_openai_compatible,
    JudgeProvider.VERCEL: _build_openai_compatible,
    # Native SDK judges plug in here (see Section 4.2):
    # JudgeProvider.ANTHROPIC: _build_anthropic,
    # JudgeProvider.GEMINI: _build_gemini,
}

def create_judge(config: JudgeConfig) -> DeepEvalBaseLLM:
    builder = JUDGE_REGISTRY.get(config.provider)
    if builder is None:
        raise EvalConfigError(f"No judge builder registered for provider {config.provider.value!r}")
    try:
        return builder(config)
    except Exception as exc:
        raise EvalConfigError(
            f"Failed to initialize {config.provider.value} judge {config.model!r}: {exc}"
        ) from exc
```

**Swapping judges requires zero changes to stage code:**
```bash
# Same dataset, same stages, different judge models:
uv run python -m deep_evals_matric.cli --judge openrouter --judge-model openai/gpt-4o-mini
uv run python -m deep_evals_matric.cli --judge vercel --judge-model anthropic/claude-3.5-sonnet
```

### 3.4 Shared Resilience Contract (`evaluation/resilience.py`)

Every judge metric measurement passes through `run_metric_factories()` → `measure_with_resilience()`:
- **Retryable failures only:** HTTP `{408, 409, 425, 429, 500, 502, 503, 504, 529}`, `TimeoutError`, `ConnectionError`, and transient message markers (`"rate limit"`, `"overloaded"`, `"service unavailable"`, etc.). Auth/400/validation errors fail immediately.
- **Backoff & `Retry-After`:** Honors numeric or HTTP-date `Retry-After` headers (capped at `120s`); otherwise `min(base_delay * 2^(attempt-1), max_delay)` with `±25%` uniform jitter.
- **Global Pacing (`RateLimiter`):** Shared across all concurrent cases via `--judge-min-interval` (RPM cap) and `--judge-max-in-flight`.
- **Circuit Breaker (`Evaluator._track_judge_health`):** After `--circuit-breaker` consecutive cases produce zero judge scores, sets `stage.judge_ready = False` on every `uses_judge=True` stage while deterministic checks continue uninterrupted.

---

## 4. Step-by-Step Guide: How to Add a New LLM-as-a-Judge Provider

Choose **Path A** if the provider exposes an OpenAI-compatible `/v1/chat/completions` endpoint (OpenAI, Groq, Together, Fireworks, DeepSeek, Ollama, vLLM, LiteLLM). Choose **Path B** if the provider requires a native SDK (Anthropic Claude, Google Gemini).

### 4.1 Path A — OpenAI-Compatible Judge Provider (Example: `groq`)

**Files to modify:** `deep_evals_matric/config.py`, `deep_evals_matric/cli.py`. (Zero changes to `judge.py`, `geval.py`, or `evaluation/*`!)

#### Step 1: Register the provider in `deep_evals_matric/config.py`
1. Add the enum value to `JudgeProvider`:
   ```python
   class JudgeProvider(StrEnum):
       CENT = "cent"
       OPENROUTER = "openrouter"
       VERCEL = "vercel"
       GROQ = "groq"
   ```
2. Add defaults and environment variable fallbacks to all six lookup tables:
   ```python
   _DEFAULT_MODELS[JudgeProvider.GROQ] = "llama-3.3-70b-versatile"
   _DEFAULT_BASE_URLS[JudgeProvider.GROQ] = "https://api.groq.com/openai/v1"
   _API_KEY_ENVS[JudgeProvider.GROQ] = ("DEEPEVAL_JUDGE_API_KEY", "GROQ_API_KEY")
   _BASE_URL_ENVS[JudgeProvider.GROQ] = ("DEEPEVAL_JUDGE_BASE_URL", "GROQ_BASE_URL")
   _MODEL_ENVS[JudgeProvider.GROQ] = ("DEEPEVAL_JUDGE_MODEL", "GROQ_MODEL")
   ```
3. *(Optional)* Add `(JudgeProvider.GROQ, "GROQ_API_KEY")` to `_PROVIDER_KEY_ENVS` if you want `--judge auto` to detect it automatically.

#### Step 2: Expose the choice in `deep_evals_matric/cli.py`
Update `_JUDGE_CHOICES` (or derive it dynamically so it can never drift from `JudgeProvider`):
```python
_JUDGE_CHOICES = ("auto", *(p.value for p in JudgeProvider))
```

#### Step 3: Verify
```bash
# Dry-run config resolution (no paid API call)
GROQ_API_KEY=test-key uv run python -c \
  "from deep_evals_matric.config import JudgeConfig; print(JudgeConfig.from_env('groq'))"

# Run an evaluation with the new judge
GROQ_API_KEY=gsk_... uv run python -m deep_evals_matric.cli \
  --dataset golden_dataset/afghanistan_caac_s_2026_728_eval.json \
  --judge groq --concurrency 2 --judge-min-interval 1.0
```

---

### 4.2 Path B — Native Non-OpenAI Judge Provider (Example: `anthropic` / Claude)

**Files to modify:** `deep_evals_matric/config.py`, `deep_evals_matric/judge.py`, `deep_evals_matric/cli.py`, and optionally `pyproject.toml` (`anthropic` extra is already defined in `pyproject.toml#L41`).

#### Step 1: Install the SDK extra
```bash
uv sync --extra anthropic
```

#### Step 2: Add `JudgeProvider.ANTHROPIC` in `deep_evals_matric/config.py`
Add `ANTHROPIC = "anthropic"` to `JudgeProvider` and populate:
```python
_DEFAULT_MODELS[JudgeProvider.ANTHROPIC] = "claude-3-5-sonnet-latest"
_DEFAULT_BASE_URLS[JudgeProvider.ANTHROPIC] = None  # native SDK uses default endpoint
_API_KEY_ENVS[JudgeProvider.ANTHROPIC] = ("DEEPEVAL_JUDGE_API_KEY", "ANTHROPIC_API_KEY")
_BASE_URL_ENVS[JudgeProvider.ANTHROPIC] = ("DEEPEVAL_JUDGE_BASE_URL", "ANTHROPIC_BASE_URL")
_MODEL_ENVS[JudgeProvider.ANTHROPIC] = ("DEEPEVAL_JUDGE_MODEL", "ANTHROPIC_MODEL")
```

#### Step 3: Implement a `DeepEvalBaseLLM` adapter & register it in `deep_evals_matric/judge.py`
DeepEval requires every custom judge to subclass `deepeval.models.DeepEvalBaseLLM` and implement `load_model`, `generate`, `a_generate`, and `get_model_name` (or use DeepEval's built-in `AnthropicModel` if shipped in your installed DeepEval version):

```python
# Inside deep_evals_matric/judge.py (or deep_evals_matric/judges/anthropic.py)
from deepeval.models import DeepEvalBaseLLM

class AnthropicJudgeModel(DeepEvalBaseLLM):
    """DeepEval judge adapter backed by the official Anthropic SDK."""

    def __init__(self, config: JudgeConfig) -> None:
        self._config = config
        self._sync_client: Any = None
        self._async_client: Any = None
        super().__init__(model=config.model)

    def load_model(self) -> Any:
        if self._sync_client is None:
            try:
                import anthropic
            except ImportError as exc:
                raise EvalConfigError(
                    "anthropic SDK not installed; run `uv sync --extra anthropic`"
                ) from exc
            kwargs = {"api_key": self._config.api_key}
            if self._config.base_url:
                kwargs["base_url"] = self._config.base_url
            self._sync_client = anthropic.Anthropic(**kwargs)
            self._async_client = anthropic.AsyncAnthropic(**kwargs)
        return self._sync_client

    def generate(self, prompt: str, *args: Any, **kwargs: Any) -> str:
        client = self.load_model()
        msg = client.messages.create(
            model=self._config.model,
            max_tokens=2048,
            temperature=self._config.temperature,
            messages=[{"role": "user", "content": prompt}],
        )
        return "".join(block.text for block in msg.content if getattr(block, "type", "") == "text")

    async def a_generate(self, prompt: str, *args: Any, **kwargs: Any) -> str:
        self.load_model()
        msg = await self._async_client.messages.create(
            model=self._config.model,
            max_tokens=2048,
            temperature=self._config.temperature,
            messages=[{"role": "user", "content": prompt}],
        )
        return "".join(block.text for block in msg.content if getattr(block, "type", "") == "text")

    def get_model_name(self) -> str:
        return self._config.model
```

Then register `JudgeProvider.ANTHROPIC: AnthropicJudgeModel` in `JUDGE_REGISTRY` inside `judge.py` and expose `"anthropic"` in `cli.py::_JUDGE_CHOICES`.

> **Resilience Compatibility:** `deep_evals_matric/evaluation/resilience.py` **already** includes `529` in `RETRYABLE_STATUS_CODES` and `"overloaded"` in `RETRYABLE_MESSAGE_MARKERS`, so Anthropic overload errors automatically trigger exponential backoff + `Retry-After` handling with zero edits to `resilience.py`!

#### Step 4: Write an offline unit test for the judge factory
- Verify `JudgeConfig.from_env("anthropic")` raises `EvalConfigError` when `ANTHROPIC_API_KEY` is missing.
- Verify `JudgeConfig.from_env("anthropic")` resolves `DEEPEVAL_JUDGE_API_KEY` over `ANTHROPIC_API_KEY`.
- Stub `sys.modules["anthropic"]`, call `create_judge(cfg)`, and assert `judge.get_model_name()` and `await judge.a_generate("...")`.

---

## 5. Step-by-Step Guide: How to Add New Evaluation Metrics

### 5.1 Adding a Deterministic (Non-LLM) Metric

Deterministic metrics are fast, free, repeatable, and **must never depend on `self.judge_ready`**. They can either extend an existing stage (e.g., adding Mean Reciprocal Rank `retrieval_mrr` to `RetrievalStage`) or live in their own stage (e.g., `CitationStage`).

#### Worked Example: Adding `retrieval_mrr` (Mean Reciprocal Rank) to `RetrievalStage`

1. **Declare the threshold in `deep_evals_matric/config.py`:**
   ```python
   METRIC_THRESHOLDS: Final[dict[str, float]] = {
       ...,
       "retrieval_keyword": 1.0,
       "retrieval_mrr": 0.5,   # <-- pass when the first matching chunk is in rank 1 or 2
   }
   ```
   *(If lower is better—like latency or token count—also add the key to `LOWER_IS_BETTER` in `deep_evals_matric/evaluation/base.py`.)*

2. **Implement the pure scoring function in `deep_evals_matric/evaluation/retrieval.py`:**
   ```python
   RETRIEVAL_MRR_KEY: Final[str] = "retrieval_mrr"

   def compute_mrr(contexts: list[str], keywords: list[str]) -> float:
       """Reciprocal rank (1/rank) of the first chunk containing ALL keywords, or 0.0."""
       for rank, chunk in enumerate(contexts, start=1):
           lowered = chunk.lower()
           if all(kw.lower() in lowered for kw in keywords):
               return round(1.0 / rank, 4)
       return 0.0
   ```

3. **Record the score inside `RetrievalStage.run()` (before the `judge_ready` gate!):**
   ```python
   if case.expected_evidence_keywords:
       matched = check_keywords(response.context, case.expected_evidence_keywords)
       result.scores[RETRIEVAL_KEYWORD_KEY] = 1.0 if matched else 0.0
       result.pass_fail[RETRIEVAL_KEYWORD_KEY] = matched

       mrr = compute_mrr(response.context, case.expected_evidence_keywords)
       result.scores[RETRIEVAL_MRR_KEY] = mrr
       result.pass_fail[RETRIEVAL_MRR_KEY] = passes_threshold(RETRIEVAL_MRR_KEY, mrr)
   ```

4. **Check aggregation category in `deep_evals_matric/metrics.py::_guess_category()`:**
   Because `"retrieval"` is in `"retrieval_mrr"`, `_guess_category()` automatically classifies it as `MetricCategory.DATASET_RETRIEVER`. For metrics with other prefixes, add an explicit branch in `_guess_category()`.

5. **Unit-test completely offline:**
   ```python
   async def test_retrieval_stage_scores_mrr_without_judge() -> None:
       stage = RetrievalStage(judge=None, include_contextual_relevancy=False)
       case = TestCase(
           id="r1", question="q", expected_answer="a", tier="t", test_type="t",
           expected_evidence_keywords=["Doha", "Special Representative"],
           scoring_mode=ScoringMode.RETRIEVAL_ONLY,
       )
       resp = AgentResponse(
           input_query="q", actual_answer="",
           context=["unrelated chunk", "Special Representative met in Doha"],
           context_metadata=[], latency_ms=12.0,
       )
       outcome = await stage.run(case, resp)
       assert outcome.scores["retrieval_mrr"] == 0.5
       assert outcome.pass_fail["retrieval_mrr"] is True
   ```

#### Creating a Brand-New Deterministic Stage (e.g., `FormatStage` or `ToolsStage`)
If the metric belongs to a new concern (not retrieval/generator/security/latency):
1. Create `deep_evals_matric/evaluation/<stage_name>.py` implementing a `@dataclass` with:
   - `name: str = "<stage_name>"`
   - `uses_judge: bool = False`
   - `judge_ready: bool = True`
   - `async def run(self, case: TestCase, response: AgentResponse) -> MetricRunResult`
   - `def preflight(self) -> None: ...`
2. Register it in `deep_evals_matric/evaluation/runner.py`:
   - Add `"<stage_name>"` to `STAGE_NAMES`.
   - Add `"<stage_name>": lambda: <StageClass>()` inside `build_stages()`.
3. Run it immediately via CLI:
   ```bash
   uv run python -m deep_evals_matric.cli --stages retrieval,<stage_name>,latency --mode retrieval
   ```

---

### 5.2 Adding an LLM-as-a-Judge Metric

LLM-based metrics come in two flavors:
- **Built-in DeepEval metrics** (e.g., `ContextualPrecisionMetric`, `ContextualRecallMetric`, `HallucinationMetric`, `BiasMetric`, `ToxicityMetric`).
- **Custom rubric metrics (`GEval`)** defined in `deep_evals_matric/geval.py`.

Both follow the exact same **Lazy Metric Factory** contract so every measurement gets a fresh stateful metric instance, is protected by `resilience.py`, and fails fast during `Evaluator._preflight_judge()`.

#### Worked Example: Adding a Custom `GEval` Metric (`grounded_citations`) to `GeneratorStage`

1. **Register the score key & threshold in `deep_evals_matric/config.py`:**
   ```python
   METRIC_THRESHOLDS: Final[dict[str, float]] = {
       ...,
       "grounded_citations": 0.8,
   }
   ```

2. **Define the criteria and `GEval` factory in `deep_evals_matric/geval.py`:**
   ```python
   GROUNDED_CITATIONS_CRITERIA = """\
   Evaluate whether every factual claim in the actual output is supported by the
   retrieved context and avoids fabricated citations, document names, or page numbers.
   - Score 10 if every claim and citation directly matches the retrieved context.
   - Penalize invented citations or claims unsupported by the retrieved context.
   """

   def make_grounded_citations_geval(judge: DeepEvalBaseLLM | None) -> GEval:
       """GEval: verify claims and citations are grounded in retrieved context."""
       return GEval(
           name="Grounded Citations",
           criteria=GROUNDED_CITATIONS_CRITERIA,
           evaluation_params=[
               SingleTurnParams.INPUT,
               SingleTurnParams.ACTUAL_OUTPUT,
               SingleTurnParams.RETRIEVAL_CONTEXT,
           ],
           threshold=METRIC_THRESHOLDS["grounded_citations"],
           model=judge,
           async_mode=True,  # CRITICAL: Evaluator awaits metric.a_measure()
       )
   ```
   > **Built-in DeepEval metric alternative:** Instead of `geval.py`, instantiate the built-in class directly inside the stage factory with `threshold=METRIC_THRESHOLDS[KEY], model=judge, include_reason=False` (same pattern as `AnswerRelevancyMetric` and `FaithfulnessMetric`).

3. **Register `(score_key, factory)` in the owning stage (`deep_evals_matric/evaluation/generator.py`):**
   ```python
   GROUNDED_CITATIONS_KEY: Final[str] = "grounded_citations"

   def build_generator_metric_factories(
       judge: DeepEvalBaseLLM | None,
   ) -> list[tuple[str, MetricFactory]]:
       ...
       return [
           (ANSWER_RELEVANCY_KEY, make_answer_relevancy),
           (FAITHFULNESS_KEY, make_faithfulness),
           (CORRECTNESS_KEY, lambda: make_correctness_geval(judge)),
           (GROUNDED_CITATIONS_KEY, lambda: make_grounded_citations_geval(judge)),
       ]
   ```
   **Why this automatically wires everything else:**
   - `GeneratorStage.preflight()` calls every factory once before case #1 to catch misconfigured judges immediately.
   - `GeneratorStage.run()` runs every factory through `run_metric_factories()` (retry + backoff + `Retry-After` + `RateLimiter` + error isolation).
   - `metrics.py::build_judge_metric_factories()` automatically picks it up via `*build_generator_metric_factories(judge)`.
   - `metrics.py::aggregate_results()`, `results.py`, and `reporter.py` automatically aggregate, persist, and display it in the summary table!

4. **Optional conditional gating (for targeted metrics):**
   If a judge metric should only run on a subset of test cases (like `security_prompt_injection`), write a small predicate in `geval.py` (e.g., `wants_citation_check(case: TestCase) -> bool`) and check it inside the stage's `run()` method while keeping `preflight()` constructing the maximal factory set.

5. **Unit-test deterministically with zero API calls:**
   Inject fake factories into the stage via `metric_factories=` to verify pass/fail thresholds, retry behavior, and unscored error handling without hitting any LLM endpoint:
   ```python
   class _StubMetric:
       def __init__(self, score: float) -> None:
           self._score = score
       async def a_measure(self, test_case: LLMTestCase) -> float:
           return self._score

   async def test_generator_stage_scores_custom_metric_offline() -> None:
       stage = GeneratorStage(
           metric_factories=[("grounded_citations", lambda: _StubMetric(0.85))],
           policy=RetryPolicy(max_retries=1),
       )
       outcome = await stage.run(full_case, agent_response)
       assert outcome.scores == {"grounded_citations": 0.85}
       assert outcome.pass_fail == {"grounded_citations": True}
   ```

---

## 6. Quick Reference: CLI & Verification Commands

```bash
# 1. Run retrieval + latency only (zero judge API calls, fast CI gate)
uv run python -m deep_evals_matric.cli --stages retrieval,latency --mode retrieval

# 2. Run full evaluation with a specific judge and rate-limit safety
uv run python -m deep_evals_matric.cli \
  --dataset golden_dataset/ \
  --judge openrouter \
  --judge-model openai/gpt-4o-mini \
  --concurrency 2 \
  --judge-min-interval 0.5 \
  --retries 3 \
  --circuit-breaker 3

# 3. Run only the generator suite against a single dataset
uv run python -m deep_evals_matric.cli \
  --dataset golden_dataset/afghanistan_caac_s_2026_728_eval.json \
  --stages generator,latency \
  --judge vercel

# 4. Rebuild cumulative results/history.json from existing run directories (no API calls)
uv run python -m deep_evals_matric.cli --sync-history

# 5. Static analysis & formatting checks on the evals harness
uv run ruff check deep_evals_matric
uv run pyright deep_evals_matric
```
