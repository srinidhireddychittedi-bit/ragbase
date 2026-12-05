"""RagService: the one entry point shared by the Streamlit UI and the FastAPI service.

It owns the long-lived resources (vector store, database, cached pipelines) and
implements the use cases: store uploads, index documents, answer a question inside
a conversation (persisting messages and a query log), and record feedback.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import OrderedDict
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langchain_core.language_models import BaseChatModel
from sqlalchemy.orm import Session, sessionmaker

from ragbase import repository as repo
from ragbase.config import Settings
from ragbase.db import create_db_engine, init_db
from ragbase.ingestor import count_pages
from ragbase.model import describe_llm
from ragbase.pipeline import RagPipeline, build_pipeline, create_store
from ragbase.presentation import result_to_message
from ragbase.uploader import StoredFile, store_uploads
from ragbase.vector_store import VectorStore

logger = logging.getLogger(__name__)

_MAX_CACHED_PIPELINES = 8

NotFoundError = repo.NotFoundError


@dataclass
class AskOutcome:
    conversation_id: str
    message_id: int
    message: dict[str, Any]
    """The answer as a JSON-serialisable message (see presentation.result_to_message)."""
    latency_ms: float


class RagService:
    def __init__(
        self,
        settings: Settings,
        store: VectorStore | None = None,
        sessions: sessionmaker | None = None,
        llm: BaseChatModel | None = None,
    ) -> None:
        """``store``, ``sessions`` and ``llm`` can be injected (tests use fakes)."""
        self.settings = settings
        self.store = store or create_store(settings)
        if sessions is None:
            settings.data_dir.mkdir(parents=True, exist_ok=True)
            sessions = init_db(create_db_engine(settings.resolved_database_url))
        self.sessions = sessions
        self.llm = llm
        self.model_name = describe_llm(settings) if llm is None else type(llm).__name__
        self._pipelines: OrderedDict[tuple[str, ...], RagPipeline] = OrderedDict()
        self._lock = threading.Lock()

    @contextmanager
    def session(self) -> Iterator[Session]:
        """A transaction: commits on success, rolls back on any exception."""
        with self.sessions.begin() as session:
            yield session

    # --- documents ---------------------------------------------------------------

    def save_uploads(
        self, uploads: Iterable[tuple[str, bytes]]
    ) -> tuple[list[StoredFile], list[str]]:
        return store_uploads(uploads, self.settings.uploads_dir, self.settings.max_upload_bytes)

    def load(self, files: Sequence[StoredFile]) -> RagPipeline:
        """Index ``files`` if needed and return a (cached) pipeline scoped to them."""
        key = tuple(sorted(f.sha256 for f in files))
        with self._lock:
            if key in self._pipelines:
                self._pipelines.move_to_end(key)
                return self._pipelines[key]
            # Built under the lock so two requests never index the same file at once.
            start = time.perf_counter()
            pipeline = build_pipeline(files, self.settings, self.store, llm=self.llm)
            self._register(files, pipeline.ingest.file_hashes)
            ingest = pipeline.ingest
            logger.info(
                "loaded %d document(s)",
                len(files),
                extra={
                    "documents": len(files),
                    "new_files": len(ingest.new_files),
                    "reused_files": len(ingest.reused_files),
                    "new_chunks": ingest.new_chunks,
                    "duration_ms": round((time.perf_counter() - start) * 1000, 1),
                },
            )
            self._pipelines[key] = pipeline
            if len(self._pipelines) > _MAX_CACHED_PIPELINES:
                self._pipelines.popitem(last=False)  # evict the least recently used
            return pipeline

    def _register(self, files: Sequence[StoredFile], indexed_hashes: Sequence[str]) -> None:
        """Record indexed documents and their chunks in the database (idempotent)."""
        indexed = set(indexed_hashes)
        with self.session() as session:
            for file in files:
                if file.sha256 not in indexed or repo.get_document_by_hash(session, file.sha256):
                    continue
                repo.register_document(
                    session,
                    file_hash=file.sha256,
                    filename=file.name,
                    pages=count_pages(file.path),
                    storage_path=str(file.path),
                    chunks=self.store.documents([file.sha256]),
                )

    def files_for(self, document_ids: Sequence[int] | None = None) -> list[StoredFile]:
        """Stored files for the given document IDs, or for every document if None."""
        with self.session() as session:
            if document_ids is None:
                rows = repo.list_documents(session)
            else:
                rows = repo.documents_by_ids(session, document_ids)
                missing = set(document_ids) - {r.id for r in rows}
                if missing:
                    raise NotFoundError(f"unknown document id(s): {sorted(missing)}")
            return [
                StoredFile(name=r.filename, path=Path(r.storage_path), sha256=r.file_hash)
                for r in rows
            ]

    # --- questions ---------------------------------------------------------------

    def ask(
        self,
        question: str,
        files: Sequence[StoredFile],
        conversation_id: str | None = None,
        agent: bool = False,
    ) -> AskOutcome:
        """Answer ``question`` over ``files`` and persist the exchange.

        History comes from the database, so the UI and the API behave the same.
        Nothing is written if answering fails, so a failed question can be retried.
        """
        history: list[dict] = []
        if conversation_id is not None:
            with self.session() as session:
                if repo.get_conversation(session, conversation_id) is None:
                    raise NotFoundError(f"conversation {conversation_id} not found")
                history = repo.recent_messages(
                    session, conversation_id, self.settings.history_messages
                )

        pipeline = self.load(files)
        start = time.perf_counter()
        answerer = pipeline.agent if agent else pipeline.qa
        result = answerer.ask(question, history)
        latency_ms = round((time.perf_counter() - start) * 1000, 1)
        message = result_to_message(result)

        with self.session() as session:
            if conversation_id is None:
                conversation_id = repo.create_conversation(session).id
            repo.add_message(session, conversation_id, "user", question)
            reply = repo.add_message(
                session, conversation_id, "assistant", message["content"], payload=message
            )
            repo.log_query(
                session,
                question=question,
                latency_ms=latency_ms,
                model=self.model_name + (" (agent)" if agent else ""),
                chunk_ids=[
                    d.metadata["chunk_id"] for d in result.sources if "chunk_id" in d.metadata
                ],
                message_id=reply.id,
            )
            message_id = reply.id
        logger.info(
            "answered question in %.0f ms",
            latency_ms,
            extra={
                "conversation_id": conversation_id,
                "message_id": message_id,
                "latency_ms": latency_ms,
                "agent": agent,
                "answerable": message["answerable"],
                "sources": len(result.sources),
                "warnings": len(message["warnings"]),
            },
        )
        return AskOutcome(
            conversation_id, message_id, {**message, "message_id": message_id}, latency_ms
        )

    def feedback(self, message_id: int, rating: int, comment: str | None = None) -> None:
        with self.session() as session:
            repo.set_feedback(session, message_id, rating, comment)

    def conversation(self, conversation_id: str) -> list[dict[str, Any]]:
        with self.session() as session:
            conversation = repo.get_conversation(session, conversation_id)
            if conversation is None:
                raise NotFoundError(f"conversation {conversation_id} not found")
            return [
                {
                    "id": m.id,
                    "role": m.role,
                    "content": m.content,
                    "created_at": m.created_at,
                    "payload": m.payload,
                    "rating": m.feedback.rating if m.feedback else None,
                }
                for m in conversation.messages
            ]

    def stats(self) -> repo.Stats:
        with self.session() as session:
            return repo.stats(session)
