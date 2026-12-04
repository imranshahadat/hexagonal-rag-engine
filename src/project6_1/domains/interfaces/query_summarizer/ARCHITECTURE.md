# `src/project6_1/domains/interfaces/query_summarizer/` — Query Summarizer Port

## Purpose
Defines the domain contract (`BaseQuerySummarizer`) and return payload (`SummarizedQuery`) for condensing verbose user questions into concise search queries before embedding and vector search.

## File-by-File Breakdown

### `base.py`
| Symbol | Signature / Type | Inputs / Outputs | Role |
| :--- | :--- | :--- | :--- |
| `SummarizedQuery` | `TypedDict` (`text: str`, `was_summarized: bool`) | Condensed (or original) query string + boolean indicating whether condensation changed the query. | Standardized return payload allowing callers to log token/character savings or skip empty changes. |
| `BaseQuerySummarizer(ABC)` | Abstract `async summarize(query: str) -> SummarizedQuery` | Raw user question → `SummarizedQuery`. | Port contract requiring graceful passthrough (`was_summarized=False`) when disabled or when the query is already short. |

## Connections & Data Flow
- **Upstream callers:** `core/dependency/providers.py` (`get_query_summarizer`), `domains/infrastructure/llm/query_summarizer.py` (`LLMQuerySummarizer`), `scripts/chat.py`, and `tests/unit/test_query_summarizer.py`.
- **Downstream calls:** Standard library only (`abc`, `typing`).

## How to Run
```bash
# Run query summarizer unit tests
uv run pytest tests/unit/test_query_summarizer.py -v
```
