"""Wire settings, ingestion, retrieval and the LLM into a ready-to-use QA chain."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from ragbase.chain import QAChain
from ragbase.config import Settings
from ragbase.embeddings import FastEmbedder
from ragbase.ingestor import Ingestor, IngestResult
from ragbase.model import create_llm
from ragbase.retriever import FlashRankReranker, LLMRelevanceFilter, Retriever


def build_chain(
    files: Iterable[tuple[Path, str]], settings: Settings
) -> tuple[QAChain, IngestResult]:
    """Index ``(path, display_name)`` pairs and return the QA chain plus the ingest report."""
    embedder = FastEmbedder(settings.embedding_model, cache_dir=settings.models_dir)
    ingestor = Ingestor(
        embedder, settings.chunk_size, settings.chunk_overlap, max_pages=settings.max_pages
    )
    result = ingestor.ingest(files)
    llm = create_llm(settings)
    retriever = Retriever(
        result.store,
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
