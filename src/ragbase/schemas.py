"""The structured answer the LLM must return.

The field descriptions are sent to the model as part of the JSON schema (via tool
calling or JSON mode), so they double as instructions.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class Citation(BaseModel):
    source_id: int = Field(
        description="Number of the context passage that supports the answer, e.g. 2 for [2]."
    )
    file: str = Field(description="File name of that passage.")
    page: int | None = Field(default=None, description="Page number of that passage, if known.")
    quote: str = Field(
        description="A short exact quote (one sentence at most) copied from that passage."
    )


class Answer(BaseModel):
    answer: str = Field(
        description="The answer in Markdown, citing passages inline as [1], [2]. If the "
        "context does not contain the answer, say so briefly."
    )
    citations: list[Citation] = Field(
        default_factory=list,
        description="One entry per passage used. Empty when answerable is false.",
    )
    confidence: Literal["high", "medium", "low"] = Field(
        description="high: stated directly in the context; medium: needs some inference; "
        "low: only partially supported."
    )
    answerable: bool = Field(
        description="False if the context does not contain the information needed to answer."
    )
