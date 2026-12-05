"""Wire settings, ingestion, retrieval and the LLM into a ready-to-use QA chain."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from langchain_core.language_models import BaseChatModel

from ragbase.agent import DocumentAgent, DocumentLibrary
from ragbase.bm25 import BM25Index
from ragbase.chain import QAChain
from ragbase.config import RetrievalMode, Settings
from ragbase.embeddings import FastEmbedder
from ragbase.ingestor import Ingestor, IngestResult
from ragbase.model import create_llm
from ragbase.query_rewriter import LLMQueryRewriter
from ragbase.retriever import (
    FlashRankReranker,
    HybridSearcher,
    LLMRelevanceFilter,
    Retriever,
    Searcher,
    VectorSearcher,
)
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
        url=settings.qdrant_url,
    )


def create_searcher(store: VectorStore, file_hashes: list[str], settings: Settings) -> Searcher:
    vector = VectorSearcher(store, file_hashes)
    if settings.retrieval_mode is RetrievalMode.VECTOR:
        return vector
    # The BM25 index is rebuilt from the stored chunks for this set of files; it
    # takes milliseconds for a few thousand chunks, so it isn't persisted.
    keyword = BM25Index(store.documents(file_hashes))
    return HybridSearcher([vector, keyword], rrf_k=settings.rrf_k)


@dataclass
class RagPipeline:
    """Everything needed to answer questions about one set of loaded files."""

    qa: QAChain
    agent: DocumentAgent
    ingest: IngestResult


def build_pipeline(
    files: Iterable[StoredFile],
    settings: Settings,
    store: VectorStore,
    llm: BaseChatModel | None = None,
) -> RagPipeline:
    """Index any new files and build the QA chain and agent, scoped to exactly these files."""
    files = list(files)
    ingestor = Ingestor(
        store, settings.chunk_size, settings.chunk_overlap, max_pages=settings.max_pages
    )
    result = ingestor.ingest(files)
    llm = llm or create_llm(settings)
    retriever = Retriever(
        create_searcher(store, result.file_hashes, settings),
        k=settings.retriever_k,
        reranker=(
            FlashRankReranker(settings.reranker_model, cache_dir=settings.models_dir)
            if settings.rerank_enabled
            else None
        ),
        top_n=settings.rerank_top_n,
        llm_filter=LLMRelevanceFilter(llm) if settings.llm_filter_enabled else None,
    )
    rewriter = LLMQueryRewriter(llm) if settings.query_rewrite_enabled else None
    qa = QAChain(llm, retriever, history_messages=settings.history_messages, rewriter=rewriter)
    indexed_hashes = set(result.file_hashes)  # excludes files without text
    indexed = [f for f in files if f.sha256 in indexed_hashes]
    agent = DocumentAgent(
        llm,
        retriever,
        DocumentLibrary(indexed, max_pages=settings.max_pages),
        answerer=qa,
        max_tool_calls=settings.agent_max_tool_calls,
    )
    return RagPipeline(qa=qa, agent=agent, ingest=result)
