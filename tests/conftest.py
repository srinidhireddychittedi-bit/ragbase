"""Shared pytest fixtures. Nothing here downloads a model or calls an LLM."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.helpers import HashEmbedder, make_pdf


@pytest.fixture
def embedder() -> HashEmbedder:
    return HashEmbedder()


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
