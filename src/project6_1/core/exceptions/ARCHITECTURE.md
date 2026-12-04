# `src/project6_1/core/exceptions/` — Typed Exception Hierarchy

## Purpose
Defines a domain-scoped exception hierarchy rooted at `AppError`, insulating callers and the retry layer from vendor-specific SDK exceptions. Includes automatic raw-exception classification (`LLMError.from_provider_error`) used by LLM, embedding, and reranker adapters.

## File-by-File Breakdown

| File | Classes | Inheritance | Role |
| :--- | :--- | :--- | :--- |
| `base.py` | `AppError`, `ConfigError`, `APIKeyMissingError`, `ProviderError` | `AppError(Exception)` ← `ConfigError` ← `APIKeyMissingError`; `AppError` ← `ProviderError` | Root application errors for invalid config, missing API keys, and provider setup failures. |
| `llm.py` | `LLMError`, `LLMAuthError`, `LLMRateLimitError`, `LLMInvalidRequestError`, `LLMContextLengthError`, `LLMModelUnavailableError`, `LLMConnectionError`, `LLMResponseParseError`, `LLMProviderError` | All inherit from `LLMError(AppError)`; `LLMContextLengthError` and `LLMModelUnavailableError` inherit from `LLMInvalidRequestError`. | Standardized errors for chat, embedding, and rerank calls. `LLMError` stores `raw_message`, `provider`, and `status_code`. `LLMError.from_provider_error(error, provider=...)` scans `_MATCHABLE` in priority order: `LLMAuthError` → `LLMRateLimitError` → `LLMContextLengthError` → `LLMModelUnavailableError` → `LLMInvalidRequestError` → `LLMConnectionError`. |
| `ingestion.py` | `IngestionError`, `UnsupportedFileTypeError`, `FileTooLargeError`, `UploadStagingError`, `DocumentLoadError`, `IndexingError` | All inherit from `IngestionError(AppError)`. | Errors for upload staging, spoofed/unsupported file extensions, size limits, parser failures, and transactional batch indexing rollbacks. |
| `vector_store.py` | `VectorStoreError`, `VectorStoreProviderError`, `EmbeddingDimensionMismatchError` | All inherit from `VectorStoreError(AppError)`. | Errors for unknown vector-store providers, non-completed Qdrant upserts, and vector dimension mismatches. |
| `mcp.py` | `McpConnectionError`, `McpToolError` | `McpConnectionError(ProviderError)`; `McpToolError(AppError)`. | Errors for GitHub MCP server transport/installation failures and `is_error=True` MCP tool responses. |

### `LLMError.from_provider_error` Matching Rules (`llm.py`)
| Subclass | Trigger Conditions (`matches(error)`) | Retried by `core/resilience/retry.py`? |
| :--- | :--- | :--- |
| `LLMAuthError` | `"401"`, `"403"`, `"permission"`, or `"api key"` in `str(error).lower()` | No |
| `LLMRateLimitError` | `"429"` or `"quota"` in message, or `"rate"` in exception class name | **Yes** |
| `LLMContextLengthError` | Both `"context"` and `"length"` in message | No |
| `LLMModelUnavailableError` | `"404"` or `"not found"` in message | No |
| `LLMInvalidRequestError` | `"400"` in message or `"invalid"` in exception class name | No |
| `LLMConnectionError` | `"timeout"` or `"connection"` in exception class name | **Yes** |
| `LLMResponseParseError` | Not in `_MATCHABLE`; raised explicitly on empty/unparseable content | No |
| `LLMProviderError` | Not in `_MATCHABLE`; raised by factories on unregistered providers | No |

> **Extension Gotcha:** HTTP `529` (Anthropic overloaded) and `503` (service unavailable) are not currently matched by `LLMRateLimitError.matches()` or `LLMConnectionError.matches()` in `llm.py`; see `INTEGRATION_GUIDE.md` for how to extend matching when adding Anthropic.

## Connections & Data Flow
- **Upstream callers:** `core/config/settings.py`, `core/resilience/retry.py`, all `domains/infrastructure/*` builders/factories/adapters, `evaluation/bootstrap.py`, `scripts/*`, and `tests/*`.
- **Downstream calls:** Standard library only (`Exception`). No internal dependencies outside `base.py`.

## How to Run
```bash
# Run exception hierarchy and error-mapping unit tests
uv run pytest tests/unit/test_exceptions.py tests/unit/test_provider_failures.py -v
```
