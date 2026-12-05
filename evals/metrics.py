"""Retrieval and summary metrics. Plain functions, no dependencies, unit-tested.

Relevance is defined by evidence phrases instead of chunk IDs: a retrieved passage is
relevant if it contains (after normalising whitespace and case) one of the question's
evidence phrases. That keeps the labels valid when chunk size or overlap change.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence

_SPACES = re.compile(r"\s+")


def normalise(text: str) -> str:
    return _SPACES.sub(" ", text).strip().lower()


def evidence_hits(passages: Sequence[str], evidence: Sequence[str]) -> list[set[int]]:
    """For each passage (in rank order), the indexes of the evidence phrases it contains."""
    phrases = [normalise(e) for e in evidence]
    hits = []
    for passage in passages:
        text = normalise(passage)
        hits.append({i for i, phrase in enumerate(phrases) if phrase in text})
    return hits


def hit_at_k(hits: Sequence[set[int]], k: int) -> float:
    """1.0 if any of the top-k passages is relevant."""
    return 1.0 if any(hits[:k]) else 0.0


def recall_at_k(hits: Sequence[set[int]], k: int, n_evidence: int) -> float:
    """Fraction of the evidence phrases found in the top-k passages."""
    if n_evidence == 0:
        return 0.0
    found = set().union(*hits[:k]) if hits[:k] else set()
    return len(found) / n_evidence


def reciprocal_rank(hits: Sequence[set[int]]) -> float:
    """1 / rank of the first relevant passage (0 if none was retrieved)."""
    for rank, hit in enumerate(hits, start=1):
        if hit:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(hits: Sequence[set[int]], k: int, n_relevant: int) -> float:
    """Binary-relevance NDCG@k; ``n_relevant`` = relevant passages in the whole corpus."""
    dcg = sum(1.0 / math.log2(rank + 1) for rank, hit in enumerate(hits[:k], start=1) if hit)
    ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(k, n_relevant) + 1))
    return dcg / ideal if ideal else 0.0


def mean(values: Sequence[float | bool | None]) -> float | None:
    """Mean of the non-None values (None when there are none)."""
    present = [float(v) for v in values if v is not None]
    return sum(present) / len(present) if present else None


def percentile(values: Sequence[float], p: float) -> float | None:
    """The p-th percentile (0-100) with linear interpolation, like numpy's default."""
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * p / 100
    low, high = math.floor(position), math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)
