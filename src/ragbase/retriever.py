"""Retrieval pipeline: search -> FlashRank rerank -> optional LLM relevance filter.

Each stage sits behind a small Protocol, so it can be swapped or tested on its own.
"""

from __future__ import annotations

from collections.abc import Collection
from pathlib import Path
from typing import Protocol

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from ragbase.vector_store import VectorStore


class Searcher(Protocol):
    def search(self, query: str, k: int) -> list[Document]: ...


class VectorSearcher:
    """Semantic search over the chunks of a fixed set of files."""

    def __init__(self, store: VectorStore, file_hashes: Collection[str] | None = None) -> None:
        self.store = store
        self.file_hashes = file_hashes

    def search(self, query: str, k: int) -> list[Document]:
        return self.store.search(query, k=k, file_hashes=self.file_hashes)


class Reranker(Protocol):
    def rerank(self, query: str, documents: list[Document], top_n: int) -> list[Document]: ...


class FlashRankReranker:
    def __init__(self, model_name: str, cache_dir: Path | None = None) -> None:
        from flashrank import Ranker

        kwargs = {"model_name": model_name}
        if cache_dir is not None:
            cache_dir.mkdir(parents=True, exist_ok=True)
            kwargs["cache_dir"] = str(cache_dir)
        self._ranker = Ranker(**kwargs)

    def rerank(self, query: str, documents: list[Document], top_n: int) -> list[Document]:
        from flashrank import RerankRequest

        if not documents:
            return []
        passages = [{"id": i, "text": d.page_content} for i, d in enumerate(documents)]
        results = self._ranker.rerank(RerankRequest(query=query, passages=passages))
        ranked = []
        for result in results[:top_n]:
            doc = documents[result["id"]]
            ranked.append(
                Document(
                    page_content=doc.page_content,
                    metadata={**doc.metadata, "relevance_score": float(result["score"])},
                )
            )
        return ranked


_FILTER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You judge whether a passage helps answer a question. Reply with only YES or NO.",
        ),
        ("human", "Question: {question}\n\nPassage:\n{passage}\n\nIs the passage relevant?"),
    ]
)


class LLMRelevanceFilter:
    """Drop passages the LLM considers irrelevant. Runs all checks in one batch."""

    def __init__(self, llm: BaseChatModel) -> None:
        self._chain = _FILTER_PROMPT | llm | StrOutputParser()

    def filter(self, query: str, documents: list[Document]) -> list[Document]:
        if not documents:
            return []
        verdicts = self._chain.batch(
            [{"question": query, "passage": d.page_content} for d in documents],
            # Bound parallel calls so a local Ollama server isn't flooded.
            config={"max_concurrency": 4},
        )
        kept = [d for d, v in zip(documents, verdicts, strict=True) if _is_yes(v)]
        # Never return nothing just because the judge was overly strict.
        return kept or documents[:1]


def _is_yes(verdict: str) -> bool:
    return verdict.strip().strip("*.\"' ").upper().startswith("YES")


class Retriever:
    def __init__(
        self,
        searcher: Searcher,
        k: int = 8,
        reranker: Reranker | None = None,
        top_n: int = 4,
        llm_filter: LLMRelevanceFilter | None = None,
    ) -> None:
        self.searcher = searcher
        self.k = k
        self.reranker = reranker
        self.top_n = top_n
        self.llm_filter = llm_filter

    def retrieve(self, query: str) -> list[Document]:
        documents = self.searcher.search(query, k=self.k)
        if self.reranker is not None:
            documents = self.reranker.rerank(query, documents, self.top_n)
        else:
            documents = documents[: self.top_n]
        if self.llm_filter is not None:
            documents = self.llm_filter.filter(query, documents)
        return documents
