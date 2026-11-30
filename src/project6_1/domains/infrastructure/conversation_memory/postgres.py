"""PostgreSQL adapter for conversation memory.

Uses SQLAlchemy 2.0 async engine (asyncpg driver). Supports Neon
(serverless Postgres) out of the box -- append ?ssl=require to the URL if needed.
"""

from __future__ import annotations

from datetime import datetime
from typing import Optional

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    Computed,
    DateTime,
    ForeignKey,
    Index,
    Text,
    delete,
    func,
    select,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from ....core.config.settings import AppSettings
from ....core.logging.setup import get_logger
from ...interfaces.conversation_memory.base import (
    BaseConversationMemory,
    ConversationSession,
    Message,
)


class _Base(DeclarativeBase):
    """Declarative base for the conversation memory tables."""


class ConversationSessionModel(_Base):
    """``conversation_sessions`` table."""

    __tablename__ = "conversation_sessions"

    session_id: Mapped[str] = mapped_column(primary_key=True, length=255)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    ttl_seconds: Mapped[Optional[int]] = mapped_column(nullable=True)
    expires_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True),
        Computed(
            "CASE WHEN ttl_seconds IS NOT NULL "
            "THEN created_at + (ttl_seconds || ' seconds')::INTERVAL "
            "ELSE NULL END",
            persisted=True,
        ),
    )


class ConversationMessageModel(_Base):
    """``conversation_messages`` table."""

    __tablename__ = "conversation_messages"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    session_id: Mapped[str] = mapped_column(
        ForeignKey("conversation_sessions.session_id", ondelete="CASCADE"),
        length=255,
    )
    role: Mapped[str] = mapped_column(length=50)
    content: Mapped[str] = mapped_column(Text)
    # NOTE: the attribute cannot be named `metadata` (reserved by SQLAlchemy),
    # so the DB column "metadata" is mapped to the attribute `meta`.
    meta: Mapped[dict] = mapped_column(
        "metadata", JSONB, default=dict, server_default=text("'{}'::jsonb")
    )
    timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    __table_args__ = (
        CheckConstraint("role IN ('user', 'assistant', 'system')", name="valid_role"),
        Index("idx_messages_session_id", "session_id", "timestamp"),
    )


class PostgresConversationMemory(BaseConversationMemory):
    """PostgreSQL-backed conversation memory with TTL support (SQLAlchemy async)."""

    def __init__(self, settings: AppSettings) -> None:
        self._settings = settings
        self._log = get_logger().bind(component="conversation_memory")
        self._engine: Optional[AsyncEngine] = None
        self._session_factory: Optional[async_sessionmaker[AsyncSession]] = None
        self._default_ttl = settings.memory_ttl_seconds
        self._max_messages_per_session = settings.memory_max_messages

    @staticmethod
    def _to_async_url(url: str) -> str:
        """Convert a sync-style DSN to SQLAlchemy's asyncpg scheme."""
        if url.startswith("postgresql+asyncpg://"):
            return url
        for prefix in ("postgresql://", "postgres://"):
            if url.startswith(prefix):
                return "postgresql+asyncpg://" + url[len(prefix):]
        return url

    async def initialize(self) -> None:
        """Create the async engine, session factory, and tables if needed."""
        self._engine = create_async_engine(
            self._to_async_url(self._settings.memory_database_url),
            echo=False,
            pool_pre_ping=True,
            pool_size=5,
            max_overflow=5,
            pool_recycle=1800,
            connect_args={"command_timeout": 30},
        )
        self._session_factory = async_sessionmaker(self._engine, expire_on_commit=False)
        async with self._engine.begin() as conn:
            await conn.run_sync(_Base.metadata.create_all)
        self._log.info("postgres_conversation_memory_initialized")

    @staticmethod
    def _to_message(row: ConversationMessageModel) -> Message:
        return Message(
            role=row.role,
            content=row.content,
            timestamp=row.timestamp,
            metadata=row.meta or {},
        )

    async def add_message(self, session_id: str, role: str, content: str,
                         metadata: Optional[dict] = None) -> None:
        """Add a message to a conversation session."""
        assert self._session_factory is not None

        async with self._session_factory() as session:
            await session.execute(
                pg_insert(ConversationSessionModel)
                .values(session_id=session_id, ttl_seconds=self._default_ttl)
                .on_conflict_do_update(
                    index_elements=[ConversationSessionModel.session_id],
                    set_={"updated_at": func.now()},
                )
            )

            session.add(
                ConversationMessageModel(
                    session_id=session_id,
                    role=role,
                    content=content,
                    meta=metadata or {},
                )
            )
            await session.flush()

            await self._enforce_max_messages(session, session_id)

            await session.commit()

    async def _enforce_max_messages(self, session: AsyncSession,
                                    session_id: str) -> None:
        """Delete oldest messages if session exceeds max message count."""
        if self._max_messages_per_session <= 0:
            return

        count = await session.scalar(
            select(func.count())
            .select_from(ConversationMessageModel)
            .where(ConversationMessageModel.session_id == session_id)
        )
        excess = (count or 0) - self._max_messages_per_session
        if excess <= 0:
            return

        oldest_ids = (
            select(ConversationMessageModel.id)
            .where(ConversationMessageModel.session_id == session_id)
            .order_by(
                ConversationMessageModel.timestamp.asc(),
                ConversationMessageModel.id.asc(),
            )
            .limit(excess)
        )
        await session.execute(
            delete(ConversationMessageModel).where(
                ConversationMessageModel.id.in_(oldest_ids)
            )
        )

    async def get_messages(self, session_id: str,
                          limit: Optional[int] = None) -> list[Message]:
        """Retrieve messages from a conversation session (oldest first)."""
        assert self._session_factory is not None

        stmt = select(ConversationMessageModel).where(
            ConversationMessageModel.session_id == session_id
        )

        async with self._session_factory() as session:
            if limit is not None:
                if limit <= 0:
                    return []
                recent = (
                    stmt.order_by(
                        ConversationMessageModel.timestamp.desc(),
                        ConversationMessageModel.id.desc(),
                    ).limit(limit)
                )
                rows = list(await session.scalars(recent))
                rows.reverse()
            else:
                rows = list(
                    await session.scalars(
                        stmt.order_by(
                            ConversationMessageModel.timestamp.asc(),
                            ConversationMessageModel.id.asc(),
                        )
                    )
                )

        return [self._to_message(r) for r in rows]

    async def get_session(self, session_id: str) -> Optional[ConversationSession]:
        """Retrieve an entire conversation session."""
        assert self._session_factory is not None

        async with self._session_factory() as session:
            row = await session.get(ConversationSessionModel, session_id)
            if row is None:
                return None

            messages = list(
                await session.scalars(
                    select(ConversationMessageModel)
                    .where(ConversationMessageModel.session_id == session_id)
                    .order_by(
                        ConversationMessageModel.timestamp.asc(),
                        ConversationMessageModel.id.asc(),
                    )
                )
            )

            return ConversationSession(
                session_id=row.session_id,
                messages=[self._to_message(m) for m in messages],
                created_at=row.created_at,
                updated_at=row.updated_at,
                ttl_seconds=row.ttl_seconds,
            )

    async def delete_session(self, session_id: str) -> bool:
        """Delete a conversation session (messages cascade at the DB level)."""
        assert self._session_factory is not None

        async with self._session_factory() as session:
            result = await session.execute(
                delete(ConversationSessionModel).where(
                    ConversationSessionModel.session_id == session_id
                )
            )
            await session.commit()
            return (result.rowcount or 0) > 0

    async def clear_expired_sessions(self) -> int:
        """Remove expired sessions based on TTL."""
        assert self._session_factory is not None

        async with self._session_factory() as session:
            result = await session.execute(
                delete(ConversationSessionModel).where(
                    ConversationSessionModel.expires_at < func.now()
                )
            )
            await session.commit()
            count = result.rowcount or 0
            self._log.info("expired_sessions_cleared", count=count)
            return count

    async def get_message_count(self, session_id: str) -> int:
        """Get the number of messages in a session."""
        assert self._session_factory is not None

        async with self._session_factory() as session:
            count = await session.scalar(
                select(func.count())
                .select_from(ConversationMessageModel)
                .where(ConversationMessageModel.session_id == session_id)
            )
            return int(count or 0)

    async def close(self) -> None:
        """Dispose of the engine and connection pool."""
        if self._engine is not None:
            await self._engine.dispose()
            self._engine = None
            self._session_factory = None
            self._log.info("postgres_conversation_memory_closed")
