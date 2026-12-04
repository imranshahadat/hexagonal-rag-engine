# `src/project6_1/domains/infrastructure/shared/` — Shared LangChain Adapter Helpers

## Purpose
Centralizes message translation and response-text extraction shared across LangChain-backed chat adapters (`openai_chat.py`, `openrouter_chat.py`, `vercel_chat.py`, `cohere_chat.py`), eliminating duplicated role-mapping and multimodal content-block parsing logic.

## File-by-File Breakdown

### `langchain_messages.py`
| Symbol | Signature / Type | Inputs / Outputs | Role |
| :--- | :--- | :--- | :--- |
| `convert_message_to_langchain()` | `(message: Message) -> Any` | `Message` (`role` in `{"system", "user", "assistant"}`) → `SystemMessage` / `HumanMessage` / `AIMessage`. | Translates domain `Message` dicts into `langchain_core.messages` objects; raises `LLMInvalidRequestError` for unknown roles. |
| `extract_text_from_content()` | `(response_content: str \| list[str \| dict[Any, Any]], *, provider_name: str) -> str` | Raw `response.content` (plain string or content-block list) → plain text string. | Concatenates `"text"` blocks or stringified blocks from structured LangChain responses; raises `LLMResponseParseError` if the resulting text is empty. |

> **Note:** `gemini_chat.py` defines its own identical private helpers (`_convert_message_to_langchain` / `_extract_text_from_content`) instead of importing from this module. New adapters (such as Anthropic) should import from `shared/langchain_messages.py`.

## Connections & Data Flow
- **Upstream callers:** `domains/infrastructure/llm/{openai_chat,openrouter_chat,vercel_chat,cohere_chat,novitia_chat}.py`.
- **Downstream calls:** `core/exceptions/llm.py` (`LLMInvalidRequestError`, `LLMResponseParseError`), `domains/interfaces/llm/base.py` (`Message`), `langchain_core.messages`.

## How to Run
```bash
# Strict type check and lint shared adapter helpers
uv run pyright src/project6_1/domains/infrastructure/shared
uv run ruff check src/project6_1/domains/infrastructure/shared
```
