# Integration & Extension Guide (`llm_fabric_errors`)

This guide documents every extension point in `llm_fabric_errors` and provides a **complete, verified worked blueprint for adding Anthropic (Claude)** as a new LLM provider—covering every file to create, every file to modify, exact interfaces, error mapping, secret redaction, dependencies, and tests.

---

## Part 1: Complete Worked Example — Adding Anthropic (Claude) as an LLM Provider

Because `pyproject.toml` **already defines** the `anthropic` optional dependency group (`anthropic = ["langchain-anthropic>=0.2", "anthropic>=0.40"]` at lines 41 & 55–58), adding native Anthropic support follows a clean hexagonal checklist across **1 new adapter file**, **1 new unit test file**, and **9 existing files** (6 required + 3 recommended).

### Summary Checklist (Anthropic / Claude)

| # | Action | File Path | Required? | Why |
| :--- | :--- | :--- | :--- | :--- |
| 1 | Install extra | `pyproject.toml` (`uv sync --extra anthropic`) | Required | Already declared at `pyproject.toml#L41`; optionally add to `[project].dependencies` if you want it installed by default. |
| 2 | **Create** adapter | `src/project6_1/domains/infrastructure/llm/anthropic_chat.py` | **Required** | Concrete `BaseLangChainLLM` implementation wrapping `langchain_anthropic.ChatAnthropic`. |
| 3 | **Modify** enum & settings | `src/project6_1/core/config/settings.py` | **Required** | Add `LLMProviderEnum.ANTHROPIC = "anthropic"` and `anthropic_api_key`, `anthropic_model`, `anthropic_base_url` fields. |
| 4 | **Modify** factory registry | `src/project6_1/domains/infrastructure/llm/factory.py` | **Required** | Register `"anthropic": AnthropicLLM` in `LLM_REGISTRY` and `"anthropic": "anthropic_api_key"` in `API_KEY_REQUIREMENTS`. (**Enforced by `test_llm_registry_covers_every_enum_value`.**) |
| 5 | **Modify** DI defaults | `src/project6_1/core/dependency/providers.py` | **Required** | Add `LLMProviderEnum.ANTHROPIC` entries to `DEFAULT_BASE_URLS` and `DEFAULT_MODELS`. |
| 6 | **Modify** env template | `example.env` | **Required** | Document `ANTHROPIC_API_KEY`, `ANTHROPIC_MODEL`, `ANTHROPIC_BASE_URL` and add `anthropic` to the `LLM_PROVIDER` comment. |
| 7 | **Modify** error mapper | `src/project6_1/core/exceptions/llm.py` | **Strongly Recommended** | Match Anthropic's HTTP `529` / `"overloaded"` (transient) and `"prompt is too long"` / `"credit balance"` errors so Tenacity retries `529` and maps context-length accurately. |
| 8 | **Modify** base model resolver | `src/project6_1/domains/infrastructure/llm/base.py` (or override `_resolve_model_name()` in `anthropic_chat.py`) | **Strongly Recommended** | Prevent `AppSettings.llm_model` default (`"gpt-4o-mini"`) from overriding `ANTHROPIC_MODEL` (see `base.py#L27-L28`). |
| 9 | **Modify** secret redaction | `src/project6_1/core/security/guard.py`, `src/project6_1/core/logging/setup.py`, `src/project6_1/domains/infrastructure/mcp_github/scanner.py` | Recommended | Add explicit `sk-ant-api03-...` pattern (already partially matched by `sk-[A-Za-z0-9\-_]{16,}`, but explicit prefix ensures labeled redaction and prevents edge-case leaks). |
| 10 | **Modify** error hint strings | `src/project6_1/evaluation/bootstrap.py#L53`, `deep_evals_matric/bootstrap.py#L97` | Optional | Include `anthropic` in the `LLM_PROVIDER=fake` rejection hint message. |
| 11 | **Create** unit tests | `tests/unit/test_anthropic_chat.py` | **Required** | Verify stubbed `ChatAnthropic` invocation, missing SDK `LLMError`, missing API key `APIKeyMissingError`, `529`/rate-limit retry, and `LLM_REGISTRY` enum parity. |

---

### Step 1: Sync the Anthropic Optional Dependency

`pyproject.toml` already includes:
```toml
[project.optional-dependencies]
anthropic = ["langchain-anthropic>=0.2", "anthropic>=0.40"]
```
Install it into `.venv` via:
```bash
uv sync --extra anthropic
# or install every optional provider extra:
uv sync --all-extras
```

---

### Step 2: Add `LLMProviderEnum.ANTHROPIC` and Settings (`src/project6_1/core/config/settings.py`)

1. Add `ANTHROPIC` to `LLMProviderEnum`:
```python
class LLMProviderEnum(StrEnum):
    FAKE = "fake"
    OPENAI = "openai"
    OPENROUTER = "openrouter"
    GEMINI = "gemini"
    COHERE = "cohere"
    VERCEL = "vercel"
    ANTHROPIC = "anthropic"
```

2. Add Anthropic credential/model fields on `AppSettings`:
```python
    # ---- Anthropic (Claude) ----
    anthropic_api_key: SecretStr | None = Field(
        default=None, validation_alias="ANTHROPIC_API_KEY"
    )
    anthropic_base_url: str | None = Field(
        default=None, validation_alias="ANTHROPIC_BASE_URL"
    )
    anthropic_model: str = Field(
        default="claude-3-5-sonnet-latest", validation_alias="ANTHROPIC_MODEL"
    )
```
> **Secret safety:** Using `SecretStr | None` guarantees `AppSettings.model_dump()` and `redacted_dict()` automatically mask `anthropic_api_key` with `***REDACTED***`.

---

### Step 3: Create the Adapter (`src/project6_1/domains/infrastructure/llm/anthropic_chat.py`)

Every LangChain chat adapter subclasses `BaseLangChainLLM` (`domains/infrastructure/llm/base.py`), which provides:
- `async def generate(self, messages: list[Message]) -> str`
- `asyncio.to_thread(self._generate, messages)` non-blocking execution
- `with_retry(..., max_attempts=max(1, self._settings.llm_max_retries))`
- `self._max_output_tokens` validation & clamping via `_output_token_limit()`
- Structured `llm_call` latency and error logging

**Important Anthropic-specific details:**
- `ChatAnthropic` requires `max_tokens` (Anthropic's Messages API requires an explicit `max_tokens`; default to e.g. `4096` when `self._max_output_tokens is None`).
- Override `_resolve_model_name()` (or fix `base.py#L28`) so `self._settings.anthropic_model` is used unless the user explicitly changed `LLM_MODEL` from its default `"gpt-4o-mini"` — otherwise `BaseLangChainLLM.__init__` line 28 will overwrite `self._model_name` with `"gpt-4o-mini"`!
- Reuse `convert_message_to_langchain` and `extract_text_from_content` from `domains/infrastructure/shared/langchain_messages.py` (which already handles Anthropic's list-of-content-blocks format `[{"type": "text", "text": "..."}]`).
- Map all SDK exceptions via `LLMError.from_provider_error(err, provider=self.PROVIDER)`.

```python
"""Anthropic Claude chat adapter built on LangChain."""

from __future__ import annotations

from typing import Any, ClassVar

from ....core.exceptions.llm import LLMError
from ...interfaces.llm.base import Message
from ..shared.langchain_messages import (
    convert_message_to_langchain,
    extract_text_from_content,
)
from .base import BaseLangChainLLM


class AnthropicLLM(BaseLangChainLLM):
    """Adapter that calls the Anthropic Messages API via langchain-anthropic."""

    PROVIDER = "anthropic"
    DEFAULT_MODEL = "claude-3-5-sonnet-latest"
    DEFAULT_MAX_TOKENS = 4096

    _OUTPUT_TOKEN_LIMITS: ClassVar[dict[str, int]] = {
        "claude-3-5-": 8192,
        "claude-3-opus": 4096,
        "claude-3-haiku": 4096,
    }

    def _get_configured_model_name(self) -> str:
        """Return the Anthropic model name from settings, or the default."""
        return self._settings.anthropic_model or self.DEFAULT_MODEL

    def _resolve_model_name(self) -> str:
        """Prefer ANTHROPIC_MODEL over the global OpenAI default in LLM_MODEL."""
        return self._get_configured_model_name()

    def _output_token_limit(self) -> int | None:
        for prefix, limit in self._OUTPUT_TOKEN_LIMITS.items():
            if self._model_name.startswith(prefix):
                return limit
        return None

    def _generate(self, messages: list[Message]) -> str:
        """Send chat messages to Anthropic synchronously and return plain text."""
        secret = self._settings.anthropic_api_key

        try:
            from langchain_anthropic import ChatAnthropic
        except ImportError as err:  # pragma: no cover
            raise LLMError(
                "langchain-anthropic is not installed; run `uv sync --extra anthropic`",
                provider=self.PROVIDER,
            ) from err

        langchain_messages = [convert_message_to_langchain(msg) for msg in messages]

        kwargs: dict[str, Any] = {
            "model_name": self._model_name,
            "api_key": secret,
            "temperature": self._settings.llm_temperature,
            "max_tokens_to_sample": self._max_output_tokens or self.DEFAULT_MAX_TOKENS,
            "timeout": self._settings.llm_timeout,
            "stop": None,
        }
        if self._settings.anthropic_base_url:
            kwargs["base_url"] = self._settings.anthropic_base_url

        try:
            client = ChatAnthropic(**kwargs)
            response = client.invoke(langchain_messages)
        except Exception as err:
            raise LLMError.from_provider_error(err, provider=self.PROVIDER) from err

        return extract_text_from_content(
            response.content,
            provider_name=self.PROVIDER,
        )
```

---

### Step 4: Register in the LLM Factory (`src/project6_1/domains/infrastructure/llm/factory.py`)

Import `AnthropicLLM` and add it to **both** maps:
```python
from .anthropic_chat import AnthropicLLM

LLM_REGISTRY: dict[str, type[BaseLLM]] = {
    "fake": FakeLLM,
    "openai": OpenAILLM,
    "openrouter": OpenRouterLLM,
    "gemini": GeminiChatModel,
    "cohere": CohereLLM,
    "vercel": VercelRouterLLM,
    "anthropic": AnthropicLLM,
}

API_KEY_REQUIREMENTS: dict[str, str] = {
    "openai": "openai_api_key",
    "openrouter": "openrouter_api_key",
    "gemini": "gemini_api_key",
    "vercel": "vercel_api_key",
    "cohere": "cohere_api_key",
    "anthropic": "anthropic_api_key",
}
```
> **Why this is mandatory:** `tests/unit/test_provider_failures.py::test_llm_registry_covers_every_enum_value` asserts `{p.value for p in LLMProviderEnum} == set(LLM_REGISTRY)`. If you add `ANTHROPIC` to `LLMProviderEnum` without updating `LLM_REGISTRY`, pytest will fail immediately.

---

### Step 5: Update Provider Default Maps (`src/project6_1/core/dependency/providers.py`)

Add `LLMProviderEnum.ANTHROPIC` to `DEFAULT_BASE_URLS` and `DEFAULT_MODELS`:
```python
DEFAULT_BASE_URLS: dict[LLMProviderEnum, str] = {
    ...,
    LLMProviderEnum.ANTHROPIC: "https://api.anthropic.com",
}

DEFAULT_MODELS: dict[LLMProviderEnum, str] = {
    ...,
    LLMProviderEnum.ANTHROPIC: "claude-3-5-sonnet-latest",
}
```

---

### Step 6: Enhance Exception Mapping (`src/project6_1/core/exceptions/llm.py`)

Anthropic returns two provider-specific transient/limit errors that `llm.py` does not yet match:
1. **HTTP `529` (`overloaded_error`)** and **HTTP `503`**: Should match `LLMRateLimitError` (or `LLMConnectionError`) so `core/resilience/retry.py::with_retry` automatically retries them with exponential backoff!
2. **`"prompt is too long"`**: Anthropic's context-window error wording does not always include the substring `"length"`, so `LLMContextLengthError.matches()` should also check `"prompt is too long"` / `"too many tokens"`.
3. **HTTP `401` / `"authentication_error"`**: Already covered by `"401"` in `LLMAuthError.matches()`, and adding `"authentication"` makes it even more resilient.

Example additions in `src/project6_1/core/exceptions/llm.py`:
```python
class LLMRateLimitError(LLMError):
    @staticmethod
    def matches(error: Exception) -> bool:
        text = str(error).lower()
        cls_name = type(error).__name__.lower()
        return any(s in text for s in ("429", "529", "quota", "overloaded")) or "rate" in cls_name

class LLMContextLengthError(LLMInvalidRequestError):
    @staticmethod
    def matches(error: Exception) -> bool:
        text = str(error).lower()
        return ("context" in text and "length" in text) or "prompt is too long" in text
```

---

### Step 7: Update Secret Redaction & `example.env`

1. **`example.env`**: Add `"anthropic"` to the `LLM_PROVIDER` comment and add:
```dotenv
# ---- Anthropic (Claude) -----------------------------------------------------------
ANTHROPIC_API_KEY="your-key-here"
ANTHROPIC_BASE_URL=""
ANTHROPIC_MODEL="claude-3-5-sonnet-latest"
```
2. **Secret Redaction Patterns** (`core/security/guard.py`, `core/logging/setup.py`, `mcp_github/scanner.py`):
   Anthropic keys use the prefix `sk-ant-api03-...`. While `re.compile(r"sk-[A-Za-z0-9\-_]{16,}")` already catches them in `guard.py` and `setup.py`, placing `re.compile(r"sk-ant-[A-Za-z0-9\-_]{16,}")` **before** the generic `sk-...` pattern gives explicit labeling (`"anthropic_api_key"` in `mcp_github/scanner.py`) and ensures future regex tightening cannot miss Anthropic keys.

---

### Step 8: Embeddings & DeepEval Judge Considerations for Anthropic

1. **Embeddings (`EMBED_PROVIDER`):** Anthropic does **not** offer a native embeddings API. Do **not** add `"anthropic"` to `EMBED_REGISTRY` (`domains/infrastructure/embed/factory.py`). `build_embed()` already checks `if provider not in EMBED_REGISTRY` and raises a clear `LLMProviderError` instructing users to pick a supported embedding provider (`gemini`, `vercel`, `cohere`, or `openrouter`). Pair `LLM_PROVIDER="anthropic"` with e.g. `EMBED_PROVIDER="cohere"` or `EMBED_PROVIDER="gemini"` in `.env`.
2. **DeepEval Judge (`deep_evals_matric/`):** `deep_evals_matric/judge.py::create_judge()` uses `deepeval.models.OpenAIModel`, which only speaks OpenAI-compatible endpoints (`cent`, `openrouter`, `vercel`). To use Claude as a DeepEval judge, you have two choices:
   - **Zero-code option:** Route Claude through OpenRouter or Vercel AI Gateway (`--judge openrouter --judge-model anthropic/claude-3.5-sonnet`).
   - **Native Anthropic judge option:** Add `JudgeProvider.ANTHROPIC = "anthropic"` in `deep_evals_matric/config.py` and branch in `deep_evals_matric/judge.py::create_judge()` to return `deepeval.models.AnthropicModel` (or a `DeepEvalBaseLLM` wrapper over `anthropic.AsyncAnthropic`).

---

### Step 9: Add Unit Tests (`tests/unit/test_anthropic_chat.py`) & Verify

Follow the stub pattern used in `tests/unit/test_embedding.py` and `tests/unit/test_gemini_embed.py` (no real network calls):
- Stub `sys.modules["langchain_anthropic"]` with a fake `ChatAnthropic` capturing constructor kwargs and returning a response with both plain-string and list-of-block `content`.
- Test missing SDK (`sys.modules["langchain_anthropic"] = None`) raises `LLMError` mentioning `langchain-anthropic` and `uv sync --extra anthropic`.
- Test missing `ANTHROPIC_API_KEY` raises `APIKeyMissingError` via `build_llm()`.
- Test `LLMError.from_provider_error()` maps Anthropic `401`, `429`, `529`/`overloaded`, and `"prompt is too long"`.
- Test `with_retry` retries transient Anthropic `LLMRateLimitError` and stops immediately on `LLMAuthError`.
- Test `redact_secrets("key sk-ant-api03-abcdefghijklmnopqrstuv")` strips the key.

Run the verification suite:
```bash
uv run pytest tests/unit/test_provider_failures.py tests/unit/test_anthropic_chat.py -v
make check
```

---

## Part 2: Blueprints for Extending Other Ports

Because every external capability sits behind a Port + Registry Factory, adding any other component follows the same pattern:

### A. Adding a New Embedding Provider (e.g., direct OpenAI `openai_embed.py`)
1. **Create** `src/project6_1/domains/infrastructure/embed/openai_embed.py` subclassing `BaseLangChainEmbed` (`PROVIDER`, `DEFAULT_EMBED_MODEL`, `_generate_embedding_sync`, `_get_configured_model_name`, `_get_provider_api_key`). Ensure output dimensions match `self._settings.qdrant_vector_size`!
2. **Modify** `src/project6_1/core/config/settings.py`: add `<provider>_embedding_model` (and API key if new).
3. **Modify** `src/project6_1/domains/infrastructure/embed/factory.py`: add to `EMBED_REGISTRY` and `EMBED_API_KEY_REQUIREMENTS`. (`CachedEmbed` wrapping is applied automatically when `EMBED_CACHE_ENABLED=true`.)
4. **Modify** `example.env` and add unit tests mirroring `tests/unit/test_embedding.py`.

### B. Adding a New Vector Store (e.g., Pinecone — settings already stubbed in `settings.py#L166-L169`)
1. **Create** `src/project6_1/domains/infrastructure/vector_store/pinecone_store.py` subclassing `BaseVectorStore` (`upsert`, `search`, `delete`).
2. **Create** a companion `BaseMetadataFilterBuilder` implementation translating `parse_filter_conditions()` output (`eq`, `neq`, `in`, `nin`, `gt`, `gte`, `lt`, `lte`) into Pinecone's filter syntax.
3. **Modify** `src/project6_1/domains/infrastructure/vector_store/factory.py`: register `"pinecone"` in `VECTOR_STORE_REGISTRY` and `API_KEY_REQUIREMENTS` (`"pinecone_api_key"`).
4. **Modify** `src/project6_1/core/dependency/providers.py::run_startup_health_checks()`: currently hardcodes a `QdrantClient` check; generalize it to probe based on `settings.vector_store_provider` (or add a `ping()` method on `BaseVectorStore`).
5. **Modify** `pyproject.toml` (add `pinecone` extra) and add unit + integration tests.

### C. Adding a New Reranker Provider (e.g., Jina / Voyage)
1. **Create** `src/project6_1/domains/infrastructure/reranker/<provider>_rerank.py` subclassing `BaseLangChainReranker` (`_get_configured_model_name`, `_get_provider_api_key`, `_rerank_sync`).
2. **Modify** `src/project6_1/core/config/settings.py` (enum + model/key fields) and `src/project6_1/domains/infrastructure/reranker/factory.py` (`RERANKER_REGISTRY`, `API_KEY_REQUIREMENTS`).
3. **Add** unit tests mirroring `tests/unit/test_reranker.py`.

### D. Adding a New Document Loader (e.g., `.pptx` or `.xlsx`)
1. **Create** `src/project6_1/domains/infrastructure/ingestion/<format>_loader.py` subclassing `BaseLoader` with `supported_extensions = ("pptx",)` and `load(source: SourceFile) -> list[Document]` (using `file_fingerprint()` + `document_id()` from `shared.py` and raising `DocumentLoadError` on corrupt files).
2. **Modify** `src/project6_1/domains/infrastructure/ingestion/factory.py`: add extension(s) to `LOADER_REGISTRY`. (`upload.py::stage_upload()` automatically accepts any extension in `LOADER_REGISTRY`!)
3. **Modify** `src/project6_1/domains/infrastructure/ingestion/upload.py`: if the format is binary (e.g., OOXML zip for `.pptx`/`.xlsx`), add its magic-byte prefix to `_MAGIC_SIGNATURES` to block spoofed extensions.
4. **Add** unit tests in `tests/unit/test_ingestion_service.py`.

### E. Adding a New Semantic Cache Backend (e.g., In-Memory or Postgres pgvector)
1. **Create** `src/project6_1/domains/infrastructure/cache/<backend>_cache.py` subclassing `BaseSemanticCache` (`lookup`, `store`, `clear`, `ping`). Remember: cache errors must degrade to misses (`None`), never crash user requests.
2. **Modify** `src/project6_1/domains/infrastructure/cache/factory.py`: add to `CACHE_REGISTRY`.
3. **Modify** `src/project6_1/core/config/settings.py` + `example.env` for backend-specific connection settings.

### F. Adding a New Evaluation Metric or Stage (`deep_evals_matric/`)
- **New metric:** Add threshold to `deep_evals_matric/config.py::METRIC_THRESHOLDS`, optionally add a `GEval` builder in `deep_evals_matric/geval.py`, and register `(key, factory)` in `evaluation/{retrieval,generator,security}.py`.
- **New stage:** Implement a dataclass conforming to `EvalStage` (`name`, `uses_judge`, `judge_ready`, `async run()`, `preflight()`) in `deep_evals_matric/evaluation/<stage>.py`, and register it in `evaluation/runner.py` (`STAGE_NAMES` + `build_stages()`).
- **New OpenAI-compatible judge provider:** Add to `JudgeProvider`, `_DEFAULT_MODELS`, `_DEFAULT_BASE_URLS`, `_API_KEY_ENVS`, `_BASE_URL_ENVS`, `_MODEL_ENVS` in `deep_evals_matric/config.py`, and add the name to `_JUDGE_CHOICES` in `deep_evals_matric/cli.py`.
