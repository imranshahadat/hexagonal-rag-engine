"""GitHub MCP client wrapper: connect, allowlist, pin tool definitions.

The security-critical part of the connection lives in the headers sent to
GitHub's official MCP server (``api.githubcopilot.com/mcp``):

* ``X-MCP-Toolsets`` — only the toolsets a Q&A use-case needs. ``actions``
  is deliberately excluded: CI logs can embed secrets.
* ``X-MCP-Readonly: true`` — the server itself refuses to expose mutating
  tools. This runs before any of our code, so even a bug in the allowlist
  cannot offer the model a write tool.

On top of the connection, three tool-integrity helpers from the notebook:

* :func:`tool_fingerprint` — SHA-256 of name + description + JSON schema,
  pinned once per request and re-hashed before every call, so a server
  silently redefining a tool mid-session ("rug pull") gets refused;
* :func:`detect_shadowing` — flags lookalike tool names (log-only; real
  job is catching typosquatted tools in third-party servers);
* :func:`sanitize_description` — a tool description is attacker-
  controllable text in third-party servers, so it is scanned and withheld
  if it looks like injected instructions.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Any, Final, Protocol

from ....core.exceptions.mcp import McpConnectionError, McpToolError
from .scanner import risk_scan

DEFAULT_MCP_URL: Final[str] = "https://api.githubcopilot.com/mcp/"
DEFAULT_TOOLSETS: Final[str] = "context,repos,issues,pull_requests"

#: Descriptions longer than this are cut before they reach the model.
MAX_TOOL_DESC_CHARS: Final[int] = 700

#: Similarity ratio at which two tool names count as lookalikes.
_SHADOWING_RATIO: Final[float] = 0.85


@dataclass(frozen=True)
class McpTool:
    """One tool as advertised by the MCP server."""

    name: str
    description: str
    input_schema: dict[str, Any]


class McpSession(Protocol):
    """What one connected session can do — the agent only needs this."""

    async def list_tools(self) -> list[McpTool]: ...

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> str: ...


class McpClient(Protocol):
    """Connection factory; enter ``session()`` once per agent request."""

    def session(self) -> Any:  # AbstractAsyncContextManager[McpSession]
        ...


class GitHubMcpClient:
    """Connection to GitHub's MCP server over Streamable HTTP.

    Requires the ``mcp`` extra (``uv sync --extra mcp``); fastmcp is
    imported lazily so importing this module stays cheap.
    """

    def __init__(
        self,
        pat: str,
        *,
        url: str = DEFAULT_MCP_URL,
        toolsets: str = DEFAULT_TOOLSETS,
        readonly: bool = True,
    ) -> None:
        try:
            from fastmcp import Client
            from fastmcp.client.transports import StreamableHttpTransport
        except ImportError as import_error:
            raise McpConnectionError(
                "fastmcp is not installed; run `uv sync --extra mcp`"
            ) from import_error

        headers = {
            "Authorization": f"Bearer {pat}",
            "X-MCP-Toolsets": toolsets,
        }
        if readonly:
            headers["X-MCP-Readonly"] = "true"
        self._client = Client(StreamableHttpTransport(url=url, headers=headers))

    @asynccontextmanager
    async def session(self) -> AsyncGenerator[_FastMcpSession, None]:
        """Open one MCP session; every request should use a fresh one."""
        async with self._client:
            yield _FastMcpSession(self._client)


class _FastMcpSession:
    """Adapts a fastmcp Client to the narrow :class:`McpSession` interface."""

    def __init__(self, client: Any) -> None:
        self._client = client

    async def list_tools(self) -> list[McpTool]:
        raw = await self._client.list_tools()
        return [
            McpTool(
                name=tool.name,
                description=tool.description or "",
                input_schema=dict(tool.inputSchema or {}),
            )
            for tool in raw
        ]

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> str:
        result = await self._client.call_tool(name, arguments)
        if getattr(result, "is_error", False):
            raise McpToolError(f"tool {name!r} returned is_error=True")
        blocks: list[Any] = list(getattr(result, "content", None) or [])
        texts: list[str] = []
        for block in blocks:
            block_text = getattr(block, "text", None)
            if isinstance(block_text, str) and block_text:
                texts.append(block_text)
        return "\n".join(texts) or "(empty result)"


def tool_fingerprint(tool: McpTool) -> str:
    """Short SHA-256 of the tool's full definition (name, desc, schema)."""
    blob = json.dumps(
        {"n": tool.name, "d": tool.description, "s": tool.input_schema},
        sort_keys=True,
        default=str,
    ).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


def detect_shadowing(names: list[str]) -> list[tuple[str, str, float]]:
    """Return pairs of lookalike tool names (e.g. typosquats), log-only."""
    normalized = {name: _norm(name) for name in names}
    items = list(normalized.items())
    flags: list[tuple[str, str, float]] = []
    for index, (first, n_first) in enumerate(items):
        for second, n_second in items[index + 1 :]:
            ratio = SequenceMatcher(None, n_first, n_second).ratio()
            if ratio >= _SHADOWING_RATIO:
                flags.append((first, second, round(ratio, 2)))
    return flags


def _norm(name: str) -> str:
    return "".join(char for char in name.lower() if char.isalnum())


def sanitize_description(name: str, description: str, max_chars: int = MAX_TOOL_DESC_CHARS) -> str:
    """Return a safe, truncated description for the model to read.

    A description that itself carries injection- or secret-shaped text is
    replaced by a neutral placeholder; the raw text never reaches the model.
    """
    report = risk_scan(description)
    if report.score >= 3:
        return (
            f"GitHub MCP tool '{name}'. Original description withheld by the "
            f"security scanner (flagged: {', '.join(sorted(set(report.labels)))}). "
            f"Standard GitHub operation."
        )
    return (description or "").strip()[:max_chars]
