# `src/project6_1/core/logging/` — Structured Logging & Secret Redaction

## Purpose
Configures process-wide structured logging via `structlog` (JSON renderer for production, colored console renderer for CLI/dev) with an automatic `redact_sensitive` processor that scrubs credential keys and API-key patterns before log serialization.

## File-by-File Breakdown

### `setup.py`
| Symbol | Signature / Type | Inputs / Outputs | Role |
| :--- | :--- | :--- | :--- |
| `_LOGGER_NAME` | `"project6_1.llm"` | Constant | Default structlog logger name. |
| `_CONFIGURED` | `bool` | Module state | Ensures `configure_logging()` only configures `structlog` once per process. |
| `_SENSITIVE_KEY_MARKERS` | `tuple[str, ...]` | Substrings: `api_key`, `apikey`, `token`, `secret`, `password`, `authorization`, `credentials`, `private_key` | Any event-dict key containing one of these substrings (case-insensitive) has its entire value replaced with `"[REDACTED]"`. |
| `_REDACT_PATTERNS` | `tuple[re.Pattern[str], ...]` | Regexes for `sk-or-v1-...`, `sk-...`, `AKIA...`, `Bearer ...`, and `api_key=...` | Scrubbed from every string value in the event dict except `error_type`. |
| `_REDACTED` | `"[REDACTED]"` | Constant | Replacement marker. |
| `redact_sensitive()` | `(logger, method_name, event_dict) -> MutableMapping[str, Any]` | `structlog` processor | Mutates and returns `event_dict` with sensitive keys and secret-shaped substrings masked. |
| `configure_logging()` | `(*, level="INFO", json_renderer=True, stream=None) -> None` | Log level, JSON vs console toggle, output stream (default `sys.stderr`). | Calls `logging.basicConfig(..., force=True)` and `structlog.configure(...)` with `merge_contextvars`, `add_log_level`, ISO `TimeStamper`, `StackInfoRenderer`, `format_exc_info`, `redact_sensitive`, and the chosen renderer. |
| `get_logger()` | `(name=_LOGGER_NAME) -> Any` | Optional logger name; returns bound structlog logger. | Lazily calls `configure_logging()` if `_CONFIGURED` is `False`. |
| `reset_logging_for_tests()` | `() -> None` | None | Resets `_CONFIGURED = False` so unit tests can reconfigure logging. |

> **Implementation Note:** Although `core/security/guard.py`'s docstring states that `core/logging/setup.py` imports its `SECRET_PATTERNS`, `setup.py` actually maintains its own 5-pattern `_REDACT_PATTERNS` tuple (which omits GitHub PATs `github_pat_`/`gh[pousr]_` and Google `AIza...` patterns present in `guard.py`).

## Connections & Data Flow
- **Upstream callers:** `src/project6_1/__init__.py`, `core/dependency/providers.py`, and all `domains/infrastructure/*` adapters (`llm/`, `embed/`, `reranker/`, `cache/`, `ingestion/`, `vector_store/`, `mcp_github/`).
- **Downstream calls:** `structlog`, Python stdlib (`logging`, `re`, `sys`).

## How to Run
```bash
# Verify log key and message secret redaction
uv run pytest tests/unit/test_provider_failures.py -k "redacted" -v
```
