"""Test helpers: a deterministic fake embedder and a tiny PDF generator.

The tests never download models or call an LLM.
"""

from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from ragbase.uploader import StoredFile


class HashEmbedder:
    """Bag-of-words hashing embedder: similar words give similar vectors."""

    dimension = 64

    def __init__(self) -> None:
        self.embedded_texts = 0  # lets tests assert that nothing was re-embedded

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dimension
        for word in re.findall(r"[a-z]+", text.lower()):
            bucket = int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dimension
            vector[bucket] += 1.0
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.embedded_texts += len(texts)
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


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


def stored(path: Path, name: str | None = None) -> StoredFile:
    """A StoredFile for a PDF on disk, as the uploader would produce it."""
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return StoredFile(name=name or path.name, path=path, sha256=digest)


class FakeToolModel(GenericFakeChatModel):
    """A fake chat model that "supports" tool calling, for structured output and agents.

    Replies are scripted: pass AIMessages, e.g. built with ``tool_reply`` or ``answer_reply``.
    It also records every prompt it receives, so tests can inspect what the LLM saw.
    """

    prompts: list = []

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, *args, **kwargs):
        self.prompts.append(list(messages))
        return super()._generate(messages, *args, **kwargs)


def fake_model(*replies) -> FakeToolModel:
    model = FakeToolModel(messages=iter(replies))
    model.prompts = []
    return model


def tool_reply(name: str, args: dict, call_id: str = "call-1") -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])


def answer_reply(
    answer: str = "Penguins live in Antarctica [1].",
    citations: list[dict] | None = None,
    confidence: str = "high",
    answerable: bool = True,
) -> AIMessage:
    """An AIMessage that structured output parses into a ragbase.schemas.Answer."""
    if citations is None:
        citations = [
            {"source_id": 1, "file": "a.pdf", "page": 2, "quote": "Penguins live in Antarctica."}
        ]
    return tool_reply(
        "Answer",
        {
            "answer": answer,
            "citations": citations,
            "confidence": confidence,
            "answerable": answerable,
        },
    )
