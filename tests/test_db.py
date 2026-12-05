"""Database layer: schema constraints, repository functions and SQL analytics."""

from datetime import datetime, timezone

import pytest
from langchain_core.documents import Document
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from ragbase import repository as repo
from ragbase.db import ChunkRow, MessageRow, create_db_engine, init_db


@pytest.fixture
def session():
    sessions = init_db(create_db_engine("sqlite://"))
    with sessions() as session:
        yield session


def chunk(chunk_id: str, index: int, page: int = 1) -> Document:
    return Document(
        page_content=f"text {index}",
        metadata={"chunk_id": chunk_id, "chunk": index, "page": page},
    )


def add_doc(session, name="a.pdf", file_hash="h" * 64, chunk_ids=("c1", "c2")):
    return repo.register_document(
        session,
        file_hash=file_hash,
        filename=name,
        pages=3,
        storage_path=f"/tmp/{name}",
        chunks=[chunk(cid, i) for i, cid in enumerate(chunk_ids)],
    )


def test_register_document_is_idempotent(session):
    first = add_doc(session)
    again = add_doc(session)
    assert first.id == again.id
    assert session.scalar(select(ChunkRow).where(ChunkRow.id == "c2")).chunk_index == 1
    assert len(repo.list_documents(session)) == 1


def test_deleting_a_document_cascades_to_chunks(session):
    document = add_doc(session)
    session.delete(document)
    session.flush()
    assert session.scalars(select(ChunkRow)).all() == []


def test_message_role_is_constrained(session):
    conversation = repo.create_conversation(session)
    with pytest.raises(IntegrityError):
        repo.add_message(session, conversation.id, "system", "nope")


def test_foreign_keys_are_enforced(session):
    with pytest.raises(IntegrityError):
        repo.add_message(session, "no-such-conversation", "user", "hi")


def test_conversation_ids_are_random_uuids(session):
    a, b = repo.create_conversation(session), repo.create_conversation(session)
    assert len(a.id) == 32 and a.id != b.id


def test_recent_messages_returns_last_n_oldest_first(session):
    conversation = repo.create_conversation(session)
    for i in range(5):
        repo.add_message(session, conversation.id, "user" if i % 2 == 0 else "assistant", str(i))
    assert [m["content"] for m in repo.recent_messages(session, conversation.id, 3)] == [
        "2",
        "3",
        "4",
    ]
    assert repo.recent_messages(session, conversation.id, 0) == []


def test_feedback_is_one_per_message_and_can_be_changed(session):
    conversation = repo.create_conversation(session)
    question = repo.add_message(session, conversation.id, "user", "q")
    answer = repo.add_message(session, conversation.id, "assistant", "a")
    repo.set_feedback(session, answer.id, 1)
    repo.set_feedback(session, answer.id, -1, "wrong page")
    assert (answer.feedback.rating, answer.feedback.comment) == (-1, "wrong page")
    with pytest.raises(ValueError, match="assistant"):
        repo.set_feedback(session, question.id, 1)
    with pytest.raises(ValueError, match="rating"):
        repo.set_feedback(session, answer.id, 5)
    with pytest.raises(repo.NotFoundError):
        repo.set_feedback(session, 999, 1)


def test_log_query_keeps_rank_order_and_skips_unknown_chunks(session):
    add_doc(session, chunk_ids=("c1", "c2", "c3"))
    log = repo.log_query(
        session,
        question="q",
        latency_ms=12.5,
        model="fake",
        chunk_ids=["c3", "not-a-chunk", "c1", "c3"],
        message_id=None,
    )
    assert log.retrieved_ids == ["c3", "c1"]
    assert [r.rank for r in log.retrieved] == [1, 2]


def test_stats(session):
    add_doc(session, "manual.pdf", "a" * 64, ("m1", "m2"))
    add_doc(session, "faq.pdf", "b" * 64, ("f1",))
    conversation = repo.create_conversation(session)
    day1 = datetime(2026, 12, 1, 10, tzinfo=timezone.utc)
    day2 = datetime(2026, 12, 2, 10, tzinfo=timezone.utc)
    for chunks, when, latency in [
        (["m1", "m2"], day1, 100.0),
        (["m2", "f1"], day1, 200.0),
        (["m1"], day2, 300.0),
    ]:
        log = repo.log_query(
            session,
            question="q",
            latency_ms=latency,
            model="fake",
            chunk_ids=chunks,
            message_id=None,
        )
        log.created_at = when
    for rating in (1, 1, -1):
        reply = repo.add_message(session, conversation.id, "assistant", "a")
        repo.set_feedback(session, reply.id, rating)
    session.flush()

    stats = repo.stats(session)
    assert stats.total_questions == 3
    assert [(d.isoformat(), n) for d, n in stats.questions_per_day] == [
        ("2026-12-01", 2),
        ("2026-12-02", 1),
    ]
    assert stats.avg_latency_ms == pytest.approx(200.0)
    assert stats.feedback_count == 3
    assert stats.thumbs_up_rate == pytest.approx(2 / 3)
    # manual.pdf was hit by all 3 questions (counted once each), faq.pdf by 1.
    assert stats.top_documents == [("manual.pdf", 3), ("faq.pdf", 1)]


def test_stats_on_empty_database(session):
    stats = repo.stats(session)
    assert (stats.total_questions, stats.avg_latency_ms, stats.thumbs_up_rate) == (0, None, None)
    assert stats.questions_per_day == [] and stats.top_documents == []


def test_message_payload_round_trips_json(session):
    conversation = repo.create_conversation(session)
    payload = {"sources": [{"id": 1, "cited": True}], "confidence": "high"}
    message = repo.add_message(session, conversation.id, "assistant", "a", payload=payload)
    session.expire_all()
    assert session.get(MessageRow, message.id).payload == payload


def test_timestamps_come_back_timezone_aware(session):
    conversation = repo.create_conversation(session)
    message = repo.add_message(session, conversation.id, "user", "hi")
    session.expire_all()
    created = session.get(MessageRow, message.id).created_at
    assert created.utcoffset() is not None and created.utcoffset().total_seconds() == 0
