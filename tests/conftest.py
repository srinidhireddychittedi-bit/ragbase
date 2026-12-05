"""Test helpers: a deterministic fake embedder and a tiny PDF generator.

The tests never download models or call an LLM.
"""

from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path

import pytest


class HashEmbedder:
    """Bag-of-words hashing embedder: similar words give similar vectors."""

    dimension = 64

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dimension
        for word in re.findall(r"[a-z]+", text.lower()):
            bucket = int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dimension
            vector[bucket] += 1.0
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


@pytest.fixture
def embedder() -> HashEmbedder:
    return HashEmbedder()


def make_pdf(path: Path, pages: list[str]) -> Path:
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas

    pdf = canvas.Canvas(str(path), pagesize=A4)
    for text in pages:
        y = 800
        for line in text.splitlines():
            pdf.drawString(50, y, line)
            y -= 14
        pdf.showPage()
    pdf.save()
    return path


@pytest.fixture
def sample_pdf(tmp_path: Path) -> Path:
    return make_pdf(
        tmp_path / "animals.pdf",
        [
            "Penguins live in the Southern Hemisphere.\nEmperor penguins breed in Antarctica.",
            "Camels store fat in their humps.\nThey can survive long periods in the desert.",
            "",
        ],
    )
