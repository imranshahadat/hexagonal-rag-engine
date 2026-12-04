---
name: mcp-github-agent
description: >-
  Use when modifying or debugging the read-only GitHub MCP Q&A agent, MCP tool
  allowlist, rug-pull fingerprinting, prompt/output injection scanners, secret
  redaction guards, or `scripts/github_chat.py` in `llm_fabric_errors`.
---

# Skill: Guarded GitHub MCP Q&A Agent & Text Security Guards (`llm_fabric_errors`)

## Exact Files Owned by This Workflow

- **MCP Agent:** `src/project6_1/domains/infrastructure/mcp_github/agent.py` (`GitHubQAAgent`, `HR_TOOL_ALLOWLIST`, `DENIED_TOOL_PATTERNS`, `CONFIRM_TOOL_PATTERNS`, `LoopLimits`, `Audit`, `Budget`, `AgentAnswer`, `GeminiModel`, `GeminiSdkModel`, `args_policy_gate`, `build_github_agent`)
- **MCP Client & Integrity:** `src/project6_1/domains/infrastructure/mcp_github/client.py` (`GitHubMcpClient`, `_FastMcpSession`, `McpTool`, `McpSession`, `McpClient`, `tool_fingerprint`, `detect_shadowing`, `sanitize_description`)
- **MCP Risk & Secret Scanner:** `src/project6_1/domains/infrastructure/mcp_github/scanner.py` (`SCAN_RULES`, `SECRET_RULES`, `OUTPUT_SCAN_RULES`, `FULL_RULES`, `RiskReport`, `risk_scan`, `redact_secrets`)
- **Exceptions:** `src/project6_1/core/exceptions/mcp.py` (`McpConnectionError`, `McpToolError`)
- **RAG Text Guards:** `src/project6_1/core/security/guard.py` (`SECRET_PATTERNS`, `_INJECTION_RULES`, `BLOCK_SCORE=4`, `WITHHELD_NOTE`, `UNTRUSTED_*`, `redact_secrets`, `scan_injection`, `sanitize_chunks`)
- **Settings:** `src/project6_1/core/config/settings.py#L229-L274` (`github_pat`, `github_mcp_url`, `github_mcp_toolsets`, `github_mcp_readonly`, `github_owner_allowlist`, `github_repo_allowlist`, `github_agent_model`, `mcp_public_mode`)
- **CLI & Tests:** `scripts/github_chat.py`, `tests/unit/test_mcp_agent.py`, `tests/unit/test_guard.py`

## Non-Negotiable 6-Stage Security Order in `GitHubQAAgent.ask()`

Never bypass or reorder these layers:
1. **Prompt screen:** Reject `len(prompt) > MAX_PROMPT_CHARS (2000)` or `risk_scan(prompt, FULL_RULES).score >= prompt_block_score (5)` before opening MCP or calling Gemini.
2. **Discovery + allowlist:** Open session with `X-MCP-Readonly: true` and `X-MCP-Toolsets` (never add `actions`); intersect discovered tools with `HR_TOOL_ALLOWLIST` (20 read-only tools) in public mode.
3. **Integrity baseline:** Run `detect_shadowing()` (log-only), pin 16-hex SHA-256 `tool_fingerprint()` per tool, and `sanitize_description()` (`score >= 3` withheld).
4. **Per-turn loop/budget caps:** Enforce `max_loop_iterations=8`, `max_tool_calls=20`, `max_total_tokens=60_000`, and `min_seconds_per_turn=1.0`.
5. **Per-tool-call pipeline (`_handle_call`):**
   - (a) Duplicate-call guard (`max_identical_calls=2`)
   - (b) Rug-pull re-verification (re-list + compare SHA-256 against baseline)
   - (c) `args_policy_gate` (block foreign `owner`/`username`/`org`/`repo`; auto-prefix search `query` with `user:<owner>`)
   - (d) `DENIED_TOOL_PATTERNS` (`delete_*`, `force_*`, `*force_push*`)
   - (e) `CONFIRM_TOOL_PATTERNS` (denied in public mode; interactive `[y/N]` in private mode)
   - (f) Execute → `risk_scan(output, OUTPUT_SCAN_RULES)` → `redact_secrets` → truncate (`max_tool_output_chars=4000`) → append `[SECURITY NOTICE]` if flagged → wrap in `<tool_output tool="...">`.
6. **Final answer:** `redact_secrets()` + `risk_scan(final, FULL_RULES)` + return `AgentAnswer` with full `audit` trail.

## Key Gotchas to Watch

- **Bypasses `BaseLLM`:** `GitHubQAAgent` uses `google.genai.Client` (`GeminiSdkModel`) directly for native function calling — swap via the `GeminiModel` protocol if migrating to another function-calling SDK.
- **Unused duplicate module:** `domains/infrastructure/mcp_github/guard.py` is an unused duplicate of `core/security/guard.py`. Edit `core/security/guard.py` for RAG guards and `mcp_github/scanner.py` for MCP scanning.
- **Duplicate test file:** `tests/test_mcp_agent.py` duplicates `tests/unit/test_mcp_agent.py` — update both (or remove the duplicate if cleaning up).
- **Separate log redaction:** `core/logging/setup.py` maintains its own 5-pattern `_REDACT_PATTERNS` instead of importing `core/security/guard.py::SECRET_PATTERNS`.

## Verification Commands

```bash
uv run pytest tests/unit/test_mcp_agent.py tests/unit/test_guard.py -v
uv run pyright src/project6_1/domains/infrastructure/mcp_github src/project6_1/core/security
```
