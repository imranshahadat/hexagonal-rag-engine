# `src/project6_1/domains/infrastructure/llm/` — Chat LLM Adapters & Query Summarizer

## Purpose
Implements the `BaseLLM` port for every member of `LLMProviderEnum` (`fake`, `openai`, `openrouter`, `gemini`, `cohere`, `vercel`), provides the shared `BaseLangChainLLM` lifecycle (retries, latency logging, `LLM_MAX_TOKENS` validation/clamping, thread offloading), exposes the registry factory (`build_llm`), and implements the `BaseQuerySummarizer` port (`LLMQuerySummarizer`).

## File-by-File Breakdown

| File | Key Symbols | Inputs / Outputs | Role |
| :--- | :--- | :--- | :--- |
| `base.py` | `BaseLangChainLLM(BaseLLM)` (`PROVIDER`, `DEFAULT_MODEL`, `generate()`, `_async_wrap()`, `_resolve_model_name()`, `_resolve_max_output_tokens()`, `_output_token_limit()`, abstract `_get_configured_model_name()`, `_generate()`) | `AppSettings`; `list[Message] -> str`. | Wraps synchronous provider `_generate()` calls in `asyncio.to_thread` + `with_retry(max_attempts=llm_max_retries)`, validates/clamps `LLM_MAX_TOKENS`, and logs `llm_call` latency & errors. |
| `builder.py` | `_resolve_attr()`, `build_provider()` | Registry, provider name, API key path, error class, `AppSettings` → adapter instance. | Checks registry membership and non-empty `SecretStr` API key (`APIKeyMissingError`) before instantiating the adapter. |
| `factory.py` | `LLM_REGISTRY` (6 providers), `API_KEY_REQUIREMENTS` (5 keyed providers; `fake` omitted), `build_llm(settings=None) -> BaseLLM`, `available_providers()` | Reads `settings.llm_provider`; returns concrete `BaseLLM` or raises `LLMProviderError` / `APIKeyMissingError`. | Registry-driven LLM factory. Covered by parity test `test_llm_registry_covers_every_enum_value`. |
| `fake_chat.py` | `FakeLLM(BaseLLM)` (`PROVIDER = "fake"`) | `list[Message]` → `"[fake:fake] <last user message>"`. | Offline deterministic test adapter requiring no key and no retries. |
| `openai_chat.py` | `OpenAILLM(BaseLangChainLLM)` (`PROVIDER = "openai"`, `DEFAULT_MODEL = "gpt-4o-mini"`) | Uses `langchain_openai.ChatOpenAI` with `openai_api_key`, `openai_base_url`, `openai_organization`, `model_kwargs={"max_tokens": ...}`. | Direct OpenAI chat adapter using `shared/langchain_messages.py` and `LLMError.from_provider_error()`. |
| `openrouter_chat.py` | `OpenRouterLLM(BaseLangChainLLM)` (`PROVIDER = "openrouter"`, `DEFAULT_MODEL = "openai/gpt-4o-mini"`) | Uses `ChatOpenAI` pointed at `openrouter_base_url` with `HTTP-Referer` and `X-Title` headers. | OpenRouter OpenAI-compatible gateway adapter. |
| `vercel_chat.py` | `VercelRouterLLM(BaseLangChainLLM)` (`PROVIDER = "vercel"`, `DEFAULT_MODEL = "openai/gpt-4o-mini"`) | Uses `ChatOpenAI` pointed at `vercel_base_url` with `HTTP-Referer` and `X-Title` headers. | Vercel AI Gateway adapter (default `LLM_PROVIDER`). |
| `gemini_chat.py` | `GeminiChatModel(BaseLangChainLLM)` (`PROVIDER = "gemini"`, `DEFAULT_MODEL = "gemini-1.5-flash"`, `_OUTPUT_TOKEN_LIMITS = {"gemini-1.5": 8192, "gemini-2.0": 8192}`), `ChatMessage`, private `_convert_message_to_langchain()`, `_extract_text_from_content()`, `_convert_provider_exception()` | Uses `langchain_google_genai.ChatGoogleGenerativeAI` with unwrapped `google_api_key` and `max_output_tokens`. | Google Gemini adapter. Clamps `LLM_MAX_TOKENS` to 8192 for Gemini 1.5/2.0. Duplicates message conversion & exception mapping locally instead of calling `shared/langchain_messages.py` and `LLMError.from_provider_error()`. |
| `cohere_chat.py` | `CohereLLM(BaseLangChainLLM)` (`PROVIDER = "cohere"`, `DEFAULT_MODEL = "command-r-plus"`) | Uses `langchain_cohere.ChatCohere` with `co_api_url` and `timeout_seconds`. | Cohere chat adapter. Note: `ChatCohere` does not accept `max_tokens` here, nor does it explicitly pass `cohere_api_key` (relies on `COHERE_API_KEY` env var). |
| `novitia_chat.py` | `OpenRouterLLM(BaseLangChainLLM)` | Unused duplicate of `openrouter_chat.py`. | **Orphaned/unregistered file** — not imported by `factory.py` or any other module. |
| `query_summarizer.py` | `LLMQuerySummarizer(BaseQuerySummarizer)`, `_SUMMARY_PREFIXES`, `_MAX_SUMMARIZE_ATTEMPTS = 2` | `AppSettings` + `BaseLLM`; `summarize(query) -> SummarizedQuery`. | Skips when disabled or `< summarizer_min_query_words`; retries once if model exceeds `summarizer_max_words`, then hard-truncates; degrades gracefully to original query on any LLM failure. |

> **Important Model-Resolution Gotcha (`base.py` lines 27–28):** `BaseLangChainLLM.__init__` assigns `self._model_name = self._get_configured_model_name()` on line 27 and immediately overwrites it on line 28 with `self._model_name = self._resolve_model_name()`, which returns `self._settings.llm_model or self.DEFAULT_MODEL`. Because `AppSettings.llm_model` defaults to `"gpt-4o-mini"`, provider-specific fields (`GEMINI_MODEL`, `OPENROUTER_MODEL`, `VERCEL_MODEL`) are overridden by `LLM_MODEL` unless a subclass overrides `_resolve_model_name()` or `LLM_MODEL` is set to the provider's model ID.

## Connections & Data Flow
- **Upstream callers:** `core/dependency/providers.py`, `evaluation/bootstrap.py`, `deep_evals_matric/bootstrap.py`, `scripts/chat.py`, `scripts/av.py`, `scripts/verify_gemini.py`, `scripts/verify_all.py`, `tests/unit/test_provider_failures.py`, `tests/unit/test_query_summarizer.py`.
- **Downstream calls:** `core/{config,exceptions,logging,resilience}`, `domains/interfaces/{llm,query_summarizer}/base.py`, `domains/infrastructure/shared/langchain_messages.py`, `langchain-openai`, `langchain-google-genai`, `langchain-cohere`.

## How to Run
```bash
# Run LLM factory, enum parity, failure mapping, and query summarizer tests
uv run pytest tests/unit/test_provider_failures.py tests/unit/test_query_summarizer.py tests/unit/test_retry.py -v

# Live chat smoke test using .env configuration
uv run python scripts/av.py
```
