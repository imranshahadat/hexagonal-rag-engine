---
name: llm-providers
description: >-
  Use when adding, modifying, or debugging Chat LLM adapters, Embedding
  adapters, Rerankers, Query Summarizer, provider factories, AppSettings
  provider credentials, LLM exception mapping, or Tenacity retry logic in
  `llm_fabric_errors`.
---

# Skill: LLM, Embedding & Reranker Providers (`llm_fabric_errors`)

## Exact Files Owned by This Workflow

| Concern | Port (`domains/interfaces/`) | Adapters & Factory (`domains/infrastructure/`) | Core Support (`core/`) |
| :--- | :--- | :--- | :--- |
| **Chat LLMs** | `llm/base.py` (`BaseLLM`, `Message`) | `llm/{base,builder,factory,fake_chat,openai_chat,openrouter_chat,gemini_chat,cohere_chat,vercel_chat}.py` + `shared/langchain_messages.py` | `config/settings.py`, `dependency/providers.py`, `exceptions/llm.py`, `resilience/retry.py` |
| **Embeddings** | `embed/base.py` (`BaseEmbed`, `EmbedRequest`) | `embed/{base,builder,factory,cached_embed,gemini_embed,vercel_embed,cohere_embed,openrouter_embed}.py` | Same + `numpy` float32 check in `embed/base.py` |
| **Rerankers** | `reranker/base.py` (`BaseReranker`, `RerankRequest`, `RerankResult`) | `reranker/{base,builder,factory,cohere_rerank}.py` | Same |
| **Query Summarizer** | `query_summarizer/base.py` | `llm/query_summarizer.py` (`LLMQuerySummarizer`) | `dependency/providers.py::get_query_summarizer` |

## Exact Checklist: Add a New Chat LLM Provider (e.g., Anthropic)

1. **`pyproject.toml`**: Ensure optional extra exists (`anthropic` already exists at line 41) → `uv sync --extra <name>`.
2. **`src/project6_1/core/config/settings.py`**:
   - Add enum member to `LLMProviderEnum`.
   - Add `<name>_api_key: SecretStr | None`, `<name>_model: str`, optional `<name>_base_url`.
3. **`src/project6_1/domains/infrastructure/llm/<name>_chat.py`**:
   - Subclass `BaseLangChainLLM`, set `PROVIDER`, `DEFAULT_MODEL`.
   - Lazy-import SDK inside `_generate()`; raise `LLMError("...; run uv sync --extra <name>", provider=self.PROVIDER)` on `ImportError`.
   - Use `convert_message_to_langchain()` and `extract_text_from_content()` from `..shared.langchain_messages`.
   - Wrap provider call exceptions with `raise LLMError.from_provider_error(err, provider=self.PROVIDER) from err`.
   - **GOTCHA:** Override `_resolve_model_name()` if you want `<name>_model` to win over `AppSettings.llm_model`'s default `"gpt-4o-mini"` (`llm/base.py#L27-L28` currently overwrites `_get_configured_model_name()` with `_resolve_model_name()`!).
4. **`src/project6_1/domains/infrastructure/llm/factory.py`**:
   - Register `"<name>": <AdapterClass>` in `LLM_REGISTRY` (mandatory — enforced by `test_llm_registry_covers_every_enum_value`).
   - Register `"<name>": "<name>_api_key"` in `API_KEY_REQUIREMENTS`.
5. **`src/project6_1/core/dependency/providers.py`**: Add entries to `DEFAULT_BASE_URLS` and `DEFAULT_MODELS`.
6. **`src/project6_1/core/exceptions/llm.py`**: Check `_MATCHABLE` rules (`LLMRateLimitError` should match provider transient codes like `529`/`overloaded`; `LLMContextLengthError` should match provider wording like `"prompt is too long"`). Only `LLMRateLimitError` & `LLMConnectionError` are retried by `core/resilience/retry.py`.
7. **Secret redaction**: Add provider key prefix (e.g., `sk-ant-...`) to `core/security/guard.py`, `core/logging/setup.py`, and `domains/infrastructure/mcp_github/scanner.py`.
8. **`example.env`**: Document placeholders only (never real keys).
9. **Tests**: Add `tests/unit/test_<name>_chat.py` stubbing the SDK via `sys.modules` (no network).

## Exact Checklist: Add an Embedding or Reranker Provider

- **Embedding**: Create `embed/<name>_embed.py` (`BaseLangChainEmbed`) ensuring output vector matches `self._settings.qdrant_vector_size` → register in `embed/factory.py` (`EMBED_REGISTRY`, `EMBED_API_KEY_REQUIREMENTS`). `CachedEmbed` wraps it automatically when `EMBED_CACHE_ENABLED=true`. Do **not** register chat-only providers (like `fake` or `anthropic`) in `EMBED_REGISTRY`.
- **Reranker**: Create `reranker/<name>_rerank.py` (`BaseLangChainReranker`) → register in `reranker/factory.py` (`RERANKER_REGISTRY`, `API_KEY_REQUIREMENTS`).

## Key Gotchas to Watch

- `SecretStr` handling: `ChatOpenAI`, `OpenAIEmbeddings`, and `CohereRerank` accept `SecretStr` directly; `ChatGoogleGenerativeAI` and `cohere.Client` require `.get_secret_value()`.
- `llm/novitia_chat.py` is an orphaned duplicate of `openrouter_chat.py` — do not wire it unless intentionally refactoring.
- `llm/gemini_chat.py` duplicates message conversion & exception mapping locally instead of using `shared/langchain_messages.py` and `LLMError.from_provider_error()`.
- `reranker/cohere_rerank.py#L58` sets `index = rank` (`0..top_k-1`), while `scripts/chat.py#L194` indexes `results[r["index"]]`.
- `core/dependency/providers.py#L94` (`get_query_summarizer`) passes `build_llm(settings)` without switching to `settings.summarizer_model`.

## Verification Commands

```bash
uv run pytest tests/unit/test_provider_failures.py tests/unit/test_retry.py tests/unit/test_exceptions.py tests/unit/test_base.py tests/unit/test_embedding.py tests/unit/test_gemini_embed.py tests/unit/test_reranker.py tests/unit/test_query_summarizer.py -v
uv run pyright src/project6_1/domains/infrastructure/llm src/project6_1/domains/infrastructure/embed src/project6_1/domains/infrastructure/reranker
```
