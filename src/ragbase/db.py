"""Relational storage (SQLAlchemy 2.0): documents, conversations, feedback and query logs.

SQLite by default; switching to Postgres only needs a different
``RAGBASE_DATABASE_URL`` (e.g. ``postgresql+psycopg://user:pass@host/db``) and the driver.
The vector index stays in Qdrant; this database holds everything relational.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

from sqlalchemy import (
    JSON,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    SmallInteger,
    String,
    Text,
    TypeDecorator,
    UniqueConstraint,
    create_engine,
    event,
)
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship, sessionmaker
from sqlalchemy.pool import StaticPool


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class UTCDateTime(TypeDecorator):
    """A timezone-aware UTC timestamp on every database.

    SQLite has no timezone type and returns naive datetimes; this marks them as UTC
    again on the way out, so the API always returns e.g. ``...T07:39:38+00:00``.
    """

    impl = DateTime(timezone=True)
    cache_ok = True

    def process_bind_param(self, value, dialect):
        if value is not None and value.tzinfo is not None:
            value = value.astimezone(timezone.utc)
        return value

    def process_result_value(self, value, dialect):
        if value is not None and value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value


class Base(DeclarativeBase):
    pass


class DocumentRow(Base):
    __tablename__ = "documents"

    id: Mapped[int] = mapped_column(primary_key=True)
    # The content hash is the document's identity: the same bytes are one document.
    file_hash: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    filename: Mapped[str] = mapped_column(String(255))
    pages: Mapped[int] = mapped_column(Integer)
    storage_path: Mapped[str] = mapped_column(String(1024))
    uploaded_at: Mapped[datetime] = mapped_column(UTCDateTime(), default=utcnow)

    chunks: Mapped[list[ChunkRow]] = relationship(
        back_populates="document", cascade="all, delete-orphan", passive_deletes=True
    )


class ChunkRow(Base):
    __tablename__ = "chunks"
    __table_args__ = (UniqueConstraint("document_id", "chunk_index"),)

    # Same ID as the point in Qdrant, so query logs can be joined back to documents.
    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    document_id: Mapped[int] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"), index=True
    )
    page: Mapped[int | None] = mapped_column(Integer)
    chunk_index: Mapped[int] = mapped_column(Integer)
    text_hash: Mapped[str] = mapped_column(String(64))

    document: Mapped[DocumentRow] = relationship(back_populates="chunks")


class ConversationRow(Base):
    __tablename__ = "conversations"

    # A random UUID rather than 1, 2, 3...: GET /conversations/{id} is unauthenticated,
    # so IDs must not be guessable.
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=lambda: uuid.uuid4().hex)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), default=utcnow)

    messages: Mapped[list[MessageRow]] = relationship(
        back_populates="conversation",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="MessageRow.id",
    )


class MessageRow(Base):
    __tablename__ = "messages"
    __table_args__ = (
        CheckConstraint("role IN ('user', 'assistant')", name="ck_messages_role"),
        Index("ix_messages_conversation_created", "conversation_id", "created_at"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    conversation_id: Mapped[str] = mapped_column(ForeignKey("conversations.id", ondelete="CASCADE"))
    role: Mapped[str] = mapped_column(String(16))
    content: Mapped[str] = mapped_column(Text)
    # The structured answer (citations, sources, confidence, tool calls) for
    # assistant messages, so a conversation can be shown again exactly.
    payload: Mapped[dict | None] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), default=utcnow)

    conversation: Mapped[ConversationRow] = relationship(back_populates="messages")
    feedback: Mapped[AnswerFeedbackRow | None] = relationship(
        back_populates="message", cascade="all, delete-orphan", passive_deletes=True
    )


class AnswerFeedbackRow(Base):
    __tablename__ = "answer_feedback"
    __table_args__ = (CheckConstraint("rating IN (-1, 1)", name="ck_feedback_rating"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    # One rating per answer; rating again updates it.
    message_id: Mapped[int] = mapped_column(
        ForeignKey("messages.id", ondelete="CASCADE"), unique=True
    )
    rating: Mapped[int] = mapped_column(SmallInteger)  # 1 = thumbs up, -1 = thumbs down
    comment: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), default=utcnow)

    message: Mapped[MessageRow] = relationship(back_populates="feedback")


class QueryLogRow(Base):
    __tablename__ = "query_log"

    id: Mapped[int] = mapped_column(primary_key=True)
    question: Mapped[str] = mapped_column(Text)
    latency_ms: Mapped[float]
    model: Mapped[str] = mapped_column(String(255))
    message_id: Mapped[int | None] = mapped_column(
        ForeignKey("messages.id", ondelete="SET NULL"), index=True
    )
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), default=utcnow, index=True)

    retrieved: Mapped[list[QueryLogChunkRow]] = relationship(
        cascade="all, delete-orphan", passive_deletes=True, order_by="QueryLogChunkRow.rank"
    )

    @property
    def retrieved_ids(self) -> list[str]:
        return [r.chunk_id for r in self.retrieved]


class QueryLogChunkRow(Base):
    """Which chunks a query retrieved, in rank order.

    A link table rather than a JSON array of IDs: "most-asked documents" is then a
    plain join that works the same on SQLite and Postgres.
    """

    __tablename__ = "query_log_chunks"

    query_id: Mapped[int] = mapped_column(
        ForeignKey("query_log.id", ondelete="CASCADE"), primary_key=True
    )
    chunk_id: Mapped[str] = mapped_column(
        ForeignKey("chunks.id", ondelete="CASCADE"), primary_key=True, index=True
    )
    rank: Mapped[int] = mapped_column(Integer)


def create_db_engine(url: str) -> Engine:
    if url.startswith("sqlite"):
        kwargs: dict = {"connect_args": {"check_same_thread": False}}
        if ":memory:" in url or url == "sqlite://":
            kwargs["poolclass"] = StaticPool  # one shared in-memory DB (tests)
        engine = create_engine(url, **kwargs)
        event.listen(engine, "connect", _sqlite_pragmas)
    else:
        engine = create_engine(url, pool_pre_ping=True)
    return engine


def _sqlite_pragmas(dbapi_connection, _record) -> None:
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA foreign_keys=ON")  # SQLite ignores foreign keys otherwise
    cursor.execute("PRAGMA journal_mode=WAL")  # readers don't block the writer (UI + API)
    cursor.close()


def init_db(engine: Engine) -> sessionmaker:
    """Create missing tables and return a session factory.

    ``create_all`` is enough for a project this size; a real deployment with schema
    changes over time would use Alembic migrations instead.
    """
    Base.metadata.create_all(engine)
    return sessionmaker(engine, expire_on_commit=False)
