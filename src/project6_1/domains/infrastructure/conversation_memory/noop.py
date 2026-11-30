"""No-op implementation for when conversation memory is disabled."""

from __future__ import annotations

from typing import Optional

from ...interfaces.conversation_memory.base import (
    BaseConversationMemory,
    ConversationSession,
    Message,
)


class NoOpConversationMemory(BaseConversationMemory):
    """No-op implementation that does nothing.

    Used when MEMORY_ENABLED=false or as a fallback.
    """

    async def add_message(self, session_id: str, role: str, content: str,
                         metadata: Optional[dict] = None) -> None:
        """No-op: message is not stored."""
        pass

    async def get_messages(self, session_id: str,
                          limit: Optional[int] = None) -> list[Message]:
        """Return empty list."""
        return []

    async def get_session(self, session_id: str) -> Optional[ConversationSession]:
        """Return None."""
        return None

    async def delete_session(self, session_id: str) -> bool:
        """Return False (nothing to delete)."""
        return False

    async def clear_expired_sessions(self) -> int:
        """Return 0."""
        return 0

    async def get_message_count(self, session_id: str) -> int:
        """Return 0."""
        return 0
