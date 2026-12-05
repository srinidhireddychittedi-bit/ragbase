"""BM25 keyword search, implemented in plain Python.

Vector search is good at meaning ("canine" ~ "dog") but weak at exact tokens such
as product codes, names, numbers and rare jargon. BM25 is the classic lexical
ranking function and covers exactly that gap. The corpus here is one user's PDFs
(thousands of chunks at most), so an in-memory index is fast enough.

score(D, Q) = sum over query terms t of
    IDF(t) * tf(t, D) * (k1 + 1) / (tf(t, D) + k1 * (1 - b + b * |D| / avgdl))

- tf(t, D): how often t occurs in chunk D. The k1 term makes it saturate, so the
  10th occurrence counts far less than the 1st.
- |D| / avgdl: chunk length relative to the average; b controls how strongly long
  chunks are penalised for matching just by being long.
- IDF(t): rare terms count more than common ones.
"""

from __future__ import annotations

import heapq
import math
import re
from collections import Counter

from langchain_core.documents import Document

_TOKEN = re.compile(r"\w+")
# A short stop-word list: these words appear everywhere and only add noise.
_STOP_WORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "have",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "how",
        "do",
        "does",
        "did",
    ]
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP_WORDS]


class BM25Index:
    def __init__(self, documents: list[Document], k1: float = 1.5, b: float = 0.75) -> None:
        self.documents = documents
        self.k1 = k1
        self.b = b
        tokenized = [tokenize(d.page_content) for d in documents]
        self._term_freqs = [Counter(tokens) for tokens in tokenized]
        self._lengths = [len(tokens) for tokens in tokenized]
        self._avg_length = (sum(self._lengths) / len(documents)) if documents else 0.0
        doc_freq = Counter(term for tokens in tokenized for term in set(tokens))
        n = len(documents)
        # The "+1" inside the log (as in Lucene) keeps IDF positive even for terms
        # that occur in more than half of the chunks.
        self._idf = {
            term: math.log(1 + (n - df + 0.5) / (df + 0.5)) for term, df in doc_freq.items()
        }

    def score(self, query_terms: list[str], index: int) -> float:
        term_freqs = self._term_freqs[index]
        length_norm = 1 - self.b + self.b * self._lengths[index] / (self._avg_length or 1)
        score = 0.0
        for term in query_terms:
            tf = term_freqs.get(term, 0)
            if tf:
                score += self._idf[term] * tf * (self.k1 + 1) / (tf + self.k1 * length_norm)
        return score

    def search(self, query: str, k: int) -> list[Document]:
        """Top-``k`` chunks by BM25 score; chunks sharing no term with the query are left out."""
        terms = tokenize(query)
        if not terms or not self.documents:
            return []
        scored = ((self.score(terms, i), i) for i in range(len(self.documents)))
        top = heapq.nlargest(k, (item for item in scored if item[0] > 0))
        return [
            Document(
                page_content=self.documents[i].page_content,
                metadata={**self.documents[i].metadata, "bm25_score": score},
            )
            for score, i in top
        ]
