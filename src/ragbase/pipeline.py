"""Wire settings, ingestion, retrieval and the LLM into a ready-to-use QA chain."""

from __future__ import annotations

from collections.abc import Iterable

from ragbase.chain import QAChain
from ragbase.config import Settings
from ragbase.embeddings import FastEmbedder
from ragbase.ingestor import Ingestor, IngestResult
from ragbase.model import create_llm
from ragbase.retriever import FlashRankReranker, LLMRelevanceFilter, Retriever, VectorSearcher
from ragbase.uploader import StoredFile
from ragbase.vector_store import VectorStore, collection_name


def create_store(settings: Settings) -> VectorStore:
    """The single vector store shared by every conversation in this process."""
    embedder = FastEmbedder(settings.embedding_model, cache_dir=settings.models_dir)
    return VectorStore(
        embedder,
        collection=collection_name(
            settings.embedding_model, settings.chunk_size, settings.chunk_overlap
        ),
        path=settings.index_dir if settings.persist_index else None,
    )


def build_chain(
    files: Iterable[StoredFile], settings: Settings, store: VectorStore
) -> tuple[QAChain, IngestResult]:
    """Index any new files and return a QA chain scoped to exactly these files."""
    ingestor = Ingestor(
        store, settings.chunk_size, settings.chunk_overlap, max_pages=settings.max_pages
    )
    result = ingestor.ingest(files)
    llm = create_llm(settings)
    retriever = Retriever(
        VectorSearcher(store, result.file_hashes),
        k=settings.retriever_k,
        reranker=(
            FlashRankReranker(settings.reranker_model, cache_dir=settings.models_dir)
            if settings.rerank_enabled
            else None
        ),
        top_n=settings.rerank_top_n,
        llm_filter=LLMRelevanceFilter(llm) if settings.llm_filter_enabled else None,
    )
    return QAChain(llm, retriever, history_messages=settings.history_messages), result
