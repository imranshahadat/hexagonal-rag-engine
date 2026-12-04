# `src/project6_1/domains/interfaces/embed/` — Embedding Port

## Purpose
Defines the abstract contract (`BaseEmbed`) and input payload (`EmbedRequest`) for turning text strings into dense float embedding vectors.

## File-by-File Breakdown

### `base.py`
| Symbol | Signature / Type | Inputs / Outputs | Role |
| :--- | :--- | :--- | :--- |
| `EmbedRequest` | `TypedDict` (`text: str`) | Input dictionary carrying the string to embed. | Standardized request schema shared across all embedding adapters. |
| `BaseEmbed(ABC)` | Abstract base class | — | Port contract for every embedding provider and decorator (e.g., `CachedEmbed`). |
| `BaseEmbed.generate_embedding()` | `async (self, request: EmbedRequest) -> list[float]` | `EmbedRequest` → 1D list of floats. | Abstract method every embedding adapter must implement. |

## Connections & Data Flow
- **Upstream callers:** `domains/infrastructure/embed/base.py` (`BaseLangChainEmbed`), `cached_embed.py` (`CachedEmbed`), `factory.py` (`build_embed`), `domains/infrastructure/ingestion/service.py` (`IngestionService`), `evaluation/agent.py` (`PipelineRagAgent`), `scripts/chat.py`, `scripts/verify_all.py`, and `tests/*`.
- **Downstream calls:** Standard library only (`abc`, `typing`).

## How to Run
```bash
# Run embedding base and adapter unit tests
uv run pytest tests/unit/test_base.py tests/unit/test_embedding.py tests/unit/test_gemini_embed.py -v
```
