"""A Qdrant-backed vector store for document chunks, keyed by file content hash.

Every chunk carries the SHA-256 of the file it came from. That gives us:

- **Incremental indexing**: before embedding a file we check whether its hash is
  already stored, so unchanged files are never embedded twice, even across restarts
  when the collection lives on disk.
- **Per-conversation scoping**: one collection holds every file ever indexed;
  searches are filtered to the hashes of the files the user currently has loaded.
"""

from __future__ import annotations

import re
import threading
import uuid
from collections.abc import Collection
from pathlib import Path

from langchain_core.documents import Document
from qdrant_client import QdrantClient, models

from ragbase.embeddings import Embedder

FILE_HASH_KEY = "file_sha256"


def collection_name(embedding_model: str, chunk_size: int, chunk_overlap: int) -> str:
    """One collection per embedding model and chunking config.

    Vectors from different models (or chunks cut differently) must never be mixed,
    so changing either setting simply starts a fresh collection.
    """
    slug = re.sub(r"[^a-z0-9]+", "-", embedding_model.lower()).strip("-")
    return f"chunks_{slug}_{chunk_size}_{chunk_overlap}"


def chunk_id(file_hash: str, chunk_index: int) -> str:
    # Deterministic IDs make re-indexing a file idempotent: an upsert overwrites
    # the same points instead of adding duplicates.
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{file_hash}:{chunk_index}"))


def _file_filter(file_hashes: Collection[str] | None) -> models.Filter | None:
    if file_hashes is None:
        return None
    return models.Filter(
        must=[
            models.FieldCondition(key=FILE_HASH_KEY, match=models.MatchAny(any=list(file_hashes)))
        ]
    )


class VectorStore:
    """Qdrant collection: in memory, persisted to ``path``, or on a server at ``url``."""

    def __init__(
        self,
        embedder: Embedder,
        collection: str = "documents",
        path: Path | None = None,
        url: str | None = None,
    ) -> None:
        self.embedder = embedder
        self.collection = collection
        if url is not None:
            # A Qdrant server can be shared by several processes (UI + API).
            self.client = QdrantClient(url=url)
        elif path is None:
            self.client = QdrantClient(location=":memory:")
        else:
            path.mkdir(parents=True, exist_ok=True)
            # Local on-disk mode: no server needed. Only one client may open a
            # path at a time, so the app shares a single VectorStore instance.
            self.client = QdrantClient(path=str(path))
        # Streamlit serves each browser session from its own thread; the local
        # Qdrant client is not designed for concurrent writes, so serialize access.
        self._lock = threading.Lock()
        if not self.client.collection_exists(collection):
            self.client.create_collection(
                collection_name=collection,
                vectors_config=models.VectorParams(
                    size=embedder.dimension, distance=models.Distance.COSINE
                ),
            )

    def has_file(self, file_hash: str) -> bool:
        return self.count([file_hash]) > 0

    def add_file_chunks(self, file_hash: str, chunks: list[Document]) -> int:
        """Embed and store all chunks of one file.

        Everything is embedded before anything is written, so a failure halfway
        (e.g. a model download error) leaves no partial file behind for
        ``has_file`` to mistake for a complete one.
        """
        if not chunks:
            return 0
        vectors = self.embedder.embed_documents([c.page_content for c in chunks])
        points = [
            models.PointStruct(
                id=chunk_id(file_hash, i),
                vector=vector,
                payload={
                    FILE_HASH_KEY: file_hash,
                    "page_content": chunk.page_content,
                    "metadata": chunk.metadata,
                },
            )
            for i, (chunk, vector) in enumerate(zip(chunks, vectors, strict=True))
        ]
        with self._lock:
            self.client.upsert(collection_name=self.collection, points=points)
        return len(points)

    def count(self, file_hashes: Collection[str] | None = None) -> int:
        with self._lock:
            return self.client.count(
                self.collection, count_filter=_file_filter(file_hashes), exact=True
            ).count

    def search(
        self, query: str, k: int = 4, file_hashes: Collection[str] | None = None
    ) -> list[Document]:
        """Nearest chunks to ``query``, optionally limited to some files."""
        vector = self.embedder.embed_query(query)
        with self._lock:
            hits = self.client.query_points(
                collection_name=self.collection,
                query=vector,
                query_filter=_file_filter(file_hashes),
                limit=k,
                with_payload=True,
            ).points
        return [_to_document(hit.id, hit.payload, score=hit.score) for hit in hits]

    def documents(self, file_hashes: Collection[str] | None = None) -> list[Document]:
        """All stored chunks of the given files (used to build the keyword index)."""
        documents: list[Document] = []
        offset = None
        with self._lock:
            while True:
                records, offset = self.client.scroll(
                    self.collection,
                    scroll_filter=_file_filter(file_hashes),
                    limit=256,
                    offset=offset,
                    with_payload=True,
                )
                documents.extend(_to_document(r.id, r.payload) for r in records)
                if offset is None:
                    break
        return documents

    def close(self) -> None:
        self.client.close()


def _to_document(point_id: object, payload: dict | None, score: float | None = None) -> Document:
    payload = payload or {}
    metadata = {**payload.get("metadata", {}), "chunk_id": str(point_id)}
    if score is not None:
        metadata["score"] = score
    return Document(page_content=payload.get("page_content", ""), metadata=metadata)
