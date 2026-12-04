# `src/project6_1/domains/infrastructure/mcp_github/` — Guarded GitHub MCP Q&A Agent

## Purpose
Implements a defense-in-depth, read-only GitHub Q&A agent (`GitHubQAAgent`) that connects Google Gemini (`google-genai` SDK function calling) to GitHub's official Streamable HTTP MCP server (`https://api.githubcopilot.com/mcp/`). Enforces multi-layer prompt injection scanning, curated tool allowlisting, SHA-256 tool-definition rug-pull detection, owner/repo argument scoping, duplicate-call/loop/token budget limits, and secret redaction.

## File-by-File Breakdown

| File | Key Symbols | Inputs / Outputs | Role |
| :--- | :--- | :--- | :--- |
| `client.py` | `McpTool`, `McpSession` (`Protocol`), `McpClient` (`Protocol`), `GitHubMcpClient`, `_FastMcpSession`, `tool_fingerprint()`, `detect_shadowing()`, `sanitize_description()`, `DEFAULT_MCP_URL`, `DEFAULT_TOOLSETS`, `MAX_TOOL_DESC_CHARS = 700` | PAT + URL + toolsets + readonly flag → async session context manager. | Connects via `fastmcp` `StreamableHttpTransport` sending `Authorization: Bearer <pat>`, `X-MCP-Toolsets`, and `X-MCP-Readonly: true`. Hashes tool definitions (16-hex SHA-256) for rug-pull checks, flags lookalike tool names (`>= 0.85` SequenceMatcher ratio), and withholds poisoned descriptions (`risk_scan` score `>= 3`). |
| `scanner.py` | `Rule`, `SCAN_RULES` (12 rules), `SECRET_RULES` (7 rules), `OUTPUT_SCAN_RULES`, `FULL_RULES`, `RiskReport`, `risk_scan()`, `redact_secrets()` | Text + ruleset → `RiskReport(score, labels)` or `[REDACTED:<kind>]` text. | Weighted injection/exfiltration/secret scanner. `OUTPUT_SCAN_RULES` zeroes mention-shaped weights (`exfil_endpoint`, `exec_exfil`, `destructive`, `tool_directive`) for read-only repo data while keeping instruction-override and secret rules active. |
| `agent.py` | `HR_TOOL_ALLOWLIST` (20 read-only tools), `DENIED_TOOL_PATTERNS`, `CONFIRM_TOOL_PATTERNS`, `MAX_PROMPT_CHARS = 2000`, `public_system_instruction()`, `OWNER_SYSTEM_INSTRUCTION`, `LoopLimits`, `Audit`, `Budget`, `AgentAnswer`, `GeminiModel` (`Protocol`), `GeminiSdkModel`, `args_policy_gate()`, `count_input_tokens()`, `GitHubQAAgent`, `build_github_agent()` | User question → `AgentAnswer(text, audit, input_tokens, output_tokens, stopped_reason)`. | Runs the 6-stage guarded tool loop: (1) prompt length + `risk_scan`, (2) tool discovery + `HR_TOOL_ALLOWLIST` intersection, (3) shadowing check + SHA-256 baseline, (4) per-turn budget/loop/rate check + `generate_content`, (5) per-call duplicate guard → rug-pull re-hash → `args_policy_gate` (pins `owner`/`username`/`org`/`repo` and re-scopes `query` with `user:<owner>`) → deny/write policy → execute → `OUTPUT_SCAN_RULES` + `redact_secrets` + truncate + `<tool_output>` wrap, (6) final answer redaction + audit trail. |
| `guard.py` | Exact duplicate of `src/project6_1/core/security/guard.py` | — | **Unused duplicate module** — `agent.py` and `client.py` import from `.scanner`, not `.guard`. |

> **Important Distinction:** `GitHubQAAgent` calls `google.genai.Client` directly (`GeminiSdkModel`) for native function calling rather than going through `domains/interfaces/llm/base.py::BaseLLM` (which only supports text-in/text-out chat messages). Also note that `client.py` mentions `uv sync --extra mcp`, whereas `pyproject.toml` lists `mcp>=2.3.0` and `fastmcp>=4.1.6` directly in `[project].dependencies` (no `mcp` optional extra is defined).

## Connections & Data Flow
- **Upstream callers:** `scripts/github_chat.py`, `tests/unit/test_mcp_agent.py`, `tests/test_mcp_agent.py` (duplicate test file).
- **Downstream calls:** `core/config/settings.py`, `core/exceptions/{base,mcp}.py`, `core/logging/setup.py`, `google.genai`, `fastmcp`.

## How to Run
```bash
# Run offline unit tests covering every MCP security guard
uv run pytest tests/unit/test_mcp_agent.py -v

# Run interactive or one-shot GitHub Q&A CLI (requires GEMINI_API_KEY + GITHUB_PAT)
uv run python scripts/github_chat.py -q "What are my main Python repositories?"
```
