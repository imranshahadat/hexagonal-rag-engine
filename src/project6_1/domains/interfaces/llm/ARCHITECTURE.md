# `src/project6_1/domains/interfaces/llm/` — Chat LLM Port

## Purpose
Defines the provider-agnostic chat completion contract (`BaseLLM`) and message structure (`Message`) that all chat adapters implement and all application services depend on.

## File-by-File Breakdown

### `base.py`
| Symbol | Signature / Type | Inputs / Outputs | Role |
| :--- | :--- | :--- | :--- |
| `Message` | `TypedDict` (`role: str`, `content: str`) | Single chat turn where `role` is `"system"`, `"user"`, or `"assistant"`. | Vendor-neutral chat message payload translated by infrastructure adapters (e.g., `shared/langchain_messages.py`). |
| `BaseLLM(ABC)` | Abstract base class | — | Port interface implemented by `BaseLangChainLLM` (and all concrete provider adapters) plus `FakeLLM`. |
| `BaseLLM.generate()` | `async (self, messages: list[Message]) -> str` | Ordered message list → plain-text assistant response. | Single async chat completion method required of every LLM provider. |

## Connections & Data Flow
- **Upstream callers:** `core/dependency/providers.py` (`get_llm`), `domains/infrastructure/llm/*`, `domains/infrastructure/shared/langchain_messages.py`, `evaluation/agent.py` (`PipelineRagAgent`), `scripts/chat.py`, `scripts/verify_all.py`, and `tests/*`.
- **Downstream calls:** Standard library only (`abc`, `typing`).

## How to Run
```bash
# Run LLM factory, fake LLM, and summarizer unit tests
uv run pytest tests/unit/test_provider_failures.py tests/unit/test_query_summarizer.py -v
```
