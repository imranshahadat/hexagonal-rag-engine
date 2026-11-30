"""Vector store error hierarchy: collection, upsert and search failures."""

from __future__ import annotations

from .base import AppError


class VectorStoreError(AppError):
    """Base error for vector store operations."""


class VectorStoreProviderError(VectorStoreError):
    """Raised when .env asks for a vector store provider that isn't wired in the registry."""


class EmbeddingDimensionMismatchError(VectorStoreError):
    """An embedding's dimension does not match the vector store collection."""
