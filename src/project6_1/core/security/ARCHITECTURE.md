# `src/project6_1/core/security/` — Prompt-Injection & Secret Redaction Guards

## Purpose
Provides lightweight, dependency-free runtime text security guards for the RAG path: scrubbing leaked credentials from model answers, scoring retrieved chunks against weighted prompt-injection rules, withholding flagged chunks in place without breaking source numbering, and framing retrieved context as untrusted data.

## File-by-File Breakdown

### `guard.py`
| Symbol | Signature / Type | Inputs / Outputs | Role |
| :--- | :--- | :--- | :--- |
| `REDACTED` | `Final[str] = "[REDACTED]"` | Constant | Replacement string used by `redact_secrets()`. |
| `SECRET_PATTERNS` | `Final[tuple[re.Pattern[str], ...]]` | 8 compiled regexes | Matches OpenRouter (`sk-or-v1-...`), OpenAI/Anthropic-style (`sk-...`), AWS (`AKIA...`), `Bearer ...`, `api_key=...`, GitHub fine-grained PATs (`github_pat_...`), classic GitHub tokens (`gh[pousr]_...`), and Google API keys (`AIza...`). |
| `_INJECTION_RULES` | `Final[tuple[tuple[Pattern, str, int], ...]]` | 8 weighted `(pattern, label, weight)` tuples | Rules: `instruction_override` (+3, two patterns), `persona_hijack` (+2), `prompt_probe` (+3), `tag_spoofing` (+2), `exfiltration` (+4), `destructive` (+3), `credential_in_text` (+2). |
| `BLOCK_SCORE` | `Final[int] = 4` | Constant | Additive threshold at or above which a chunk is flagged and withheld. |
| `WITHHELD_NOTE` | `Final[str]` | Constant | Replacement text for withheld chunks (keeps list length and `[1]`/`[2]` citation indices intact). |
| `UNTRUSTED_BEGIN`, `UNTRUSTED_END`, `UNTRUSTED_RULE` | `Final[str]` | Constants | `<untrusted_context>` / `</untrusted_context>` delimiters and shared system-prompt instruction telling models to treat retrieved text strictly as data. |
| `InjectionScan` | `@dataclass(frozen=True)` (`score: int`, `labels: tuple[str, ...]`, `.flagged -> bool`) | Immutable result object | Reports total score, sorted unique labels, and whether `score >= BLOCK_SCORE`. |
| `redact_secrets(text: str) -> str` | Function | Raw text → scrubbed text | Applies all `SECRET_PATTERNS` sequentially. |
| `scan_injection(text: str) -> InjectionScan` | Function | Text → `InjectionScan` | Sums weights of all matching `_INJECTION_RULES`. |
| `sanitize_chunks(chunks: Sequence[str]) -> list[str]` | Function | Sequence of chunk strings → sanitized list of equal length | Replaces any chunk with `scan_injection(chunk).flagged == True` by `WITHHELD_NOTE`. |

> **Codebase Note:** An identical copy of this module also exists at `src/project6_1/domains/infrastructure/mcp_github/guard.py` (unused by `mcp_github/agent.py`, which uses `mcp_github/scanner.py`). `core/security/guard.py` is the active module used by `scripts/chat.py` and tested by `tests/unit/test_guard.py`.

## Connections & Data Flow
- **Upstream callers:**
  - `scripts/chat.py` (`RagChat.ask` calls `sanitize_chunks` + embeds `UNTRUSTED_*`; `RagChat._render` calls `redact_secrets`)
  - `tests/unit/test_guard.py`
- **Downstream calls:** Python standard library only (`re`, `collections.abc`, `dataclasses`, `typing`). Zero external or internal dependencies.

## How to Run
```bash
# Run text guard and SSRF upload guard tests
uv run pytest tests/unit/test_guard.py -v
```
