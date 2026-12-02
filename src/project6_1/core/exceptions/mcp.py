"""Exceptions for the GitHub MCP agent."""

from __future__ import annotations

from .base import AppError, ProviderError


class McpConnectionError(ProviderError):
    """The MCP server could not be reached, or the session broke mid-run."""


class McpToolError(AppError):
    """An MCP tool call failed or the server returned an error result."""
