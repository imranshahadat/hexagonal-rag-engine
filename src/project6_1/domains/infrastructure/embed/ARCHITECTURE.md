# `src/project6_1/domains/infrastructure/embed/` — Embedding Provider Adapters

## Purpose
Implements the `BaseEmbed` port for multiple embedding backends (`gemini`, `vercel`, `cohere`, `openrouter`), wrapping calls with async thread offloading, Tenacity retries, float32/NaN/Inf vector validation, latency logging, and an optional async-safe LRU cache decorator (`CachedEmbed`).

## File-by-File Breakdown

| File | Key Symbols | Inputs / Outputs | Role |
| :--- | :--- | :--- | :--- |
| `base.py` | `BaseLangChainEmbed(BaseEmbed)` (`PROVIDER`, `DEFAULT_EMBED_MODEL`, `generate_embedding()`, `_normalize_vector()`, abstract `_generate_embedding_sync()`, `_get_configured_model_name()`, `_get_provider_api_key()`) | `EmbedRequest` → validated float32 `list[float]`. | Offloads sync SDK calls via `asyncio.to_thread`, retries via `with_retry(..., max_attempts=llm_max_retries)`, validates 1D non-empty finite float32 output (`_normalize_vector`), and logs `embedding_call` latency. |
| `builder.py` | `_get_nested_attribute()`, `build_provider_adapter()` | Registry, provider name, API key path, error class, `AppSettings` → adapter instance. | Validates registry membership and non-empty `SecretStr` API key (`APIKeyMissingError`) before instantiating the adapter. |
| `factory.py` | `EMBED_REGISTRY` (`gemini`, `vercel`, `cohere`, `openrouter`), `EMBED_API_KEY_REQUIREMENTS`, `build_embed(settings=None) -> BaseEmbed`, `available_embed_providers()` | Reads `settings.embed_provider`; raises `LLMProviderError` for chat-only/unregistered providers (e.g., `fake`, `openai`). | Builds adapter and wraps it in `CachedEmbed(embed, max_entries=s.embed_cache_size)` when `settings.embed_cache_enabled` is `True`. |
| `cached_embed.py` | `CachedEmbed(BaseEmbed)` (`PROVIDER = "cached"`, `inner_provider`, `generate_embedding()`, `stats()`) | Wraps any `BaseEmbed` with SHA-256 text keys and `OrderedDict` + `asyncio.Lock`. | In-process LRU cache avoiding duplicate embedding calls for repeated text. |
| `gemini_embed.py` | `GeminiEmbeddingModel(BaseLangChainEmbed)` (`PROVIDER = "gemini"`, `DEFAULT_EMBED_MODEL = "gemini-embedding-001"`) | Uses `langchain_google_genai.GoogleGenerativeAIEmbeddings` with `output_dimensionality=settings.qdrant_vector_size`. | Generates dimension-matched Google Gemini embeddings; maps SDK errors via `LLMError.from_provider_error()`. |
| `vercel_embed.py` | `VercelEmbeddingModel(BaseLangChainEmbed)` (`PROVIDER = "vercel"`, `DEFAULT_EMBED_MODEL = "cohere/embed-v5.0-pro"`) | Uses `langchain_openai.OpenAIEmbeddings` pointed at `vercel_base_url` with `dimensions=settings.qdrant_vector_size` and `check_embedding_ctx_length=False`. | Generates embeddings through Vercel AI Gateway. |
| `cohere_embed.py` | `CohereEmbeddingModel(BaseLangChainEmbed)` (`PROVIDER = "cohere"`, `DEFAULT_EMBED_MODEL = "embed-v5.0-fast"`) | Uses raw `cohere.Client(base_url=co_api_url).v2.embed(..., input_type="search_query", embedding_types=["float"], output_dimension=qdrant_vector_size)`. | Uses raw Cohere SDK (not LangChain) to enforce `output_dimension` matching Qdrant (`response.embeddings.float_[0]`). |
| `openrouter_embed.py` | `OpenRouterEmbeddingModel(BaseLangChainEmbed)` (`PROVIDER = "openrouter"`, `DEFAULT_EMBED_MODEL = "openai/text-embedding-3-small"`) | Uses `langchain_openai.OpenAIEmbeddings` pointed at `openrouter_base_url` with `HTTP-Referer`/`X-Title` headers and `check_embedding_ctx_length=False`. | Generates embeddings via OpenRouter (note: does **not** pass `dimensions=settings.qdrant_vector_size`, unlike `vercel_embed.py` and `gemini_embed.py`). |

## Connections & Data Flow
- **Upstream callers:** `core/dependency/providers.py` (`run_startup_health_checks`), `domains/infrastructure/ingestion/service.py` (`IngestionService._build_embed`), `evaluation/bootstrap.py`, `deep_evals_matric/bootstrap.py`, `scripts/chat.py`, `scripts/upload.py`, `scripts/verify_all.py`, `scripts/verify_gemini.py`, `scripts/check_vercel_embed.py`, `tests/unit/test_base.py`, `test_embedding.py`, `test_gemini_embed.py`, `test_provider_failures.py`.
- **Downstream calls:** `core/config/settings.py`, `core/exceptions/{base,llm}.py`, `core/logging/setup.py`, `core/resilience/retry.py`, `domains/interfaces/embed/base.py`, `numpy`, and provider SDKs (`langchain-google-genai`, `langchain-openai`, `cohere`).

## How to Run
```bash
# Run offline embedding base, Gemini stub, and cache unit tests
uv run pytest tests/unit/test_base.py tests/unit/test_embedding.py tests/unit/test_gemini_embed.py tests/unit/test_provider_failures.py -v

# Live smoke test against configured .env embed + chat provider
uv run python scripts/verify_gemini.py "sample text"
```
