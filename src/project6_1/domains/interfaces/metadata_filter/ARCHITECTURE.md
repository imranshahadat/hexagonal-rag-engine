# `src/project6_1/domains/interfaces/metadata_filter/` — Metadata Filter Port

## Purpose
Defines the provider-agnostic metadata filtering contract (`BaseMetadataFilterBuilder`), error type (`MetadataFilterError`), supported comparison operators, and edge validation/normalization helper (`parse_filter_conditions`) used to restrict vector searches to allowlisted payload fields.

## File-by-File Breakdown

### `base.py`
| Symbol | Signature / Type | Inputs / Outputs | Role |
| :--- | :--- | :--- | :--- |
| `MetadataFilterError(Exception)` | `(message: str, *, field: str = "")` | Carries `.field` attribute naming the rejected field. | Raised on disallowed field names, unsupported operators, or invalid operator value types (e.g., non-list for `in`/`nin`). |
| `SUPPORTED_OPERATORS` | `tuple[str, ...]` | `("eq", "neq", "in", "nin", "gt", "gte", "lt", "lte")` | Canonical operator set every filter builder must translate. |
| `BaseMetadataFilterBuilder(ABC)` | Abstract `build(conditions: dict[str, Any]) -> Any` | Raw/normalized conditions → backend-native filter (e.g., `qdrant_client.models.Filter`). | Port implemented by vector-store-specific filter builders. |
| `parse_filter_conditions()` | `(raw: dict[str, Any] \| None, *, allowed_fields: frozenset[str]) -> dict[str, dict[str, Any]]` | Raw filter dict + allowlist → `{field: {"op": ..., "value": ...}}`. | Normalizes shorthand `{"source": "report.pdf"}` to `{"source": {"op": "eq", "value": "report.pdf"}}`, validates against `allowed_fields`, checks operator membership, and requires `list` values for `in`/`nin`. |

## Connections & Data Flow
- **Upstream callers:**
  - `domains/infrastructure/vector_store/filter_builder.py` (`QdrantFilterBuilder`)
  - `scripts/chat.py` (`/filter` REPL command validation)
  - `scripts/verify_all.py` (offline smoke test)
  - `tests/unit/test_metadata_filter.py`
- **Downstream calls:** Standard library only (`abc`, `typing`).

## How to Run
```bash
# Run metadata filter parser and Qdrant filter builder tests
uv run pytest tests/unit/test_metadata_filter.py -v
```
