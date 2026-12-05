"""A small Qdrant-backed vector store for LangChain documents."""

from __future__ import annotations

import uuid

from langchain_core.documents import Document
from qdrant_client import QdrantClient, models

from ragbase.embeddings import Embedder


class VectorStore:
    """In-memory Qdrant collection (pass ``location`` to persist on disk)."""

    def __init__(
        self,
        embedder: Embedder,
        collection: str = "documents",
        location: str = ":memory:",
    ) -> None:
        self.embedder = embedder
        self.collection = collection
        if location == ":memory:":
            self.client = QdrantClient(location=":memory:")
        else:
            self.client = QdrantClient(path=location)
        if not self.client.collection_exists(collection):
            self.client.create_collection(
                collection_name=collection,
                vectors_config=models.VectorParams(
                    size=embedder.dimension, distance=models.Distance.COSINE
                ),
            )

    def add_documents(self, documents: list[Document], batch_size: int = 64) -> int:
        for start in range(0, len(documents), batch_size):
            batch = documents[start : start + batch_size]
            vectors = self.embedder.embed_documents([d.page_content for d in batch])
            self.client.upsert(
                collection_name=self.collection,
                points=[
                    models.PointStruct(
                        id=str(uuid.uuid4()),
                        vector=vector,
                        payload={"page_content": doc.page_content, "metadata": doc.metadata},
                    )
                    for doc, vector in zip(batch, vectors, strict=True)
                ],
            )
        return len(documents)

    def count(self) -> int:
        return self.client.count(self.collection).count

    def search(self, query: str, k: int = 4) -> list[Document]:
        hits = self.client.query_points(
            collection_name=self.collection,
            query=self.embedder.embed_query(query),
            limit=k,
            with_payload=True,
        ).points
        return [
            Document(
                page_content=hit.payload["page_content"],
                metadata={**hit.payload.get("metadata", {}), "score": hit.score},
            )
            for hit in hits
        ]
