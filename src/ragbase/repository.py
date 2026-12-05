"""All SQL lives here: small functions that take a Session and do one thing."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date

from langchain_core.documents import Document
from sqlalchemy import case, func, select
from sqlalchemy.orm import Session

from ragbase.db import (
    AnswerFeedbackRow,
    ChunkRow,
    ConversationRow,
    DocumentRow,
    MessageRow,
    QueryLogChunkRow,
    QueryLogRow,
)

# --- documents -------------------------------------------------------------------


def get_document_by_hash(session: Session, file_hash: str) -> DocumentRow | None:
    return session.scalar(select(DocumentRow).where(DocumentRow.file_hash == file_hash))


def list_documents(session: Session) -> Sequence[DocumentRow]:
    return session.scalars(select(DocumentRow).order_by(DocumentRow.id)).all()


def documents_by_ids(session: Session, ids: Sequence[int]) -> Sequence[DocumentRow]:
    return session.scalars(select(DocumentRow).where(DocumentRow.id.in_(ids))).all()


def register_document(
    session: Session,
    *,
    file_hash: str,
    filename: str,
    pages: int,
    storage_path: str,
    chunks: Sequence[Document],
) -> DocumentRow:
    """Record a document and its chunks once; registering it again is a no-op."""
    existing = get_document_by_hash(session, file_hash)
    if existing is not None:
        return existing
    document = DocumentRow(
        file_hash=file_hash, filename=filename, pages=pages, storage_path=storage_path
    )
    document.chunks = [
        ChunkRow(
            id=chunk.metadata["chunk_id"],
            page=chunk.metadata.get("page"),
            chunk_index=chunk.metadata["chunk"],
            text_hash=hashlib.sha256(chunk.page_content.encode()).hexdigest(),
        )
        for chunk in chunks
    ]
    session.add(document)
    session.flush()  # assign document.id
    return document


# --- conversations and messages ---------------------------------------------------


def create_conversation(session: Session) -> ConversationRow:
    conversation = ConversationRow()
    session.add(conversation)
    session.flush()
    return conversation


def get_conversation(session: Session, conversation_id: str) -> ConversationRow | None:
    return session.get(ConversationRow, conversation_id)


def recent_messages(session: Session, conversation_id: str, limit: int) -> list[dict]:
    """The last ``limit`` messages as ``{"role", "content"}`` dicts, oldest first."""
    if limit <= 0:
        return []
    rows = session.execute(
        select(MessageRow.role, MessageRow.content)
        .where(MessageRow.conversation_id == conversation_id)
        .order_by(MessageRow.id.desc())
        .limit(limit)
    ).all()
    return [{"role": role, "content": content} for role, content in reversed(rows)]


def add_message(
    session: Session, conversation_id: str, role: str, content: str, payload: dict | None = None
) -> MessageRow:
    message = MessageRow(
        conversation_id=conversation_id, role=role, content=content, payload=payload
    )
    session.add(message)
    session.flush()
    return message


# --- feedback --------------------------------------------------------------------


class NotFoundError(LookupError):
    pass


def set_feedback(
    session: Session, message_id: int, rating: int, comment: str | None = None
) -> AnswerFeedbackRow:
    """Create or update the rating for an assistant message."""
    if rating not in (1, -1):
        raise ValueError("rating must be 1 (thumbs up) or -1 (thumbs down)")
    message = session.get(MessageRow, message_id)
    if message is None:
        raise NotFoundError(f"message {message_id} not found")
    if message.role != "assistant":
        raise ValueError("only assistant messages can be rated")
    # Attach through the relationship so a second rating in the same session finds
    # this row and updates it instead of inserting a duplicate.
    if message.feedback is None:
        message.feedback = AnswerFeedbackRow(rating=rating)
    message.feedback.rating = rating
    message.feedback.comment = comment
    session.flush()
    return message.feedback


# --- query log -------------------------------------------------------------------


def log_query(
    session: Session,
    *,
    question: str,
    latency_ms: float,
    model: str,
    chunk_ids: Sequence[str],
    message_id: int | None,
) -> QueryLogRow:
    """Record a question with the chunks it retrieved (in rank order)."""
    # Only chunks registered in the documents table can be linked (agent-mode page
    # reads aren't chunks); dedupe while keeping the first rank.
    known = set(session.scalars(select(ChunkRow.id).where(ChunkRow.id.in_(chunk_ids))))
    ordered: list[str] = []
    for chunk_id in chunk_ids:
        if chunk_id in known and chunk_id not in ordered:
            ordered.append(chunk_id)
    log = QueryLogRow(question=question, latency_ms=latency_ms, model=model, message_id=message_id)
    log.retrieved = [QueryLogChunkRow(chunk_id=cid, rank=r) for r, cid in enumerate(ordered, 1)]
    session.add(log)
    session.flush()
    return log


# --- analytics -------------------------------------------------------------------


@dataclass
class Stats:
    total_questions: int
    questions_per_day: list[tuple[date, int]]
    avg_latency_ms: float | None
    feedback_count: int
    thumbs_up_rate: float | None
    top_documents: list[tuple[str, int]]


def stats(session: Session, top_n: int = 5) -> Stats:
    """Usage analytics with plain SQL aggregates (portable to Postgres)."""
    # date() exists on both SQLite and Postgres. (CAST(... AS DATE) doesn't work on
    # SQLite: DATE there has numeric affinity, so the cast returns just the year.)
    day = func.date(QueryLogRow.created_at)
    per_day = session.execute(
        select(day, func.count(QueryLogRow.id)).group_by(day).order_by(day)
    ).all()
    total, avg_latency = session.execute(
        select(func.count(QueryLogRow.id), func.avg(QueryLogRow.latency_ms))
    ).one()
    feedback_count, up_rate = session.execute(
        select(
            func.count(AnswerFeedbackRow.id),
            func.avg(case((AnswerFeedbackRow.rating == 1, 1.0), else_=0.0)),
        )
    ).one()
    # Number of distinct questions that retrieved at least one chunk of each document.
    asked = func.count(func.distinct(QueryLogChunkRow.query_id))
    top = session.execute(
        select(DocumentRow.filename, asked)
        .join(ChunkRow, ChunkRow.document_id == DocumentRow.id)
        .join(QueryLogChunkRow, QueryLogChunkRow.chunk_id == ChunkRow.id)
        .group_by(DocumentRow.id, DocumentRow.filename)
        .order_by(asked.desc(), DocumentRow.filename)
        .limit(top_n)
    ).all()
    return Stats(
        total_questions=total,
        questions_per_day=[(_as_date(d), n) for d, n in per_day],
        avg_latency_ms=float(avg_latency) if avg_latency is not None else None,
        feedback_count=feedback_count,
        thumbs_up_rate=float(up_rate) if up_rate is not None else None,
        top_documents=[(name, n) for name, n in top],
    )


def _as_date(value: date | str) -> date:
    # SQLite returns CAST(... AS DATE) as text; Postgres returns a date.
    return date.fromisoformat(value) if isinstance(value, str) else value
