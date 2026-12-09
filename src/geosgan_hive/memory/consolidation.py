"""Bounded input for operator-reviewed memory consolidation."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .contracts import MAX_CONTENT_BYTES, MEMORY_ID_PATTERN, _check_text


class RevisionRef(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    memory_id: Annotated[str, Field(pattern=MEMORY_ID_PATTERN.pattern)]
    revision: Annotated[int, Field(strict=True, ge=1)]


class ConsolidationRequest(BaseModel):
    """First revision is the destination. Other source records remain intact."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    sources: Annotated[tuple[RevisionRef, ...], Field(min_length=2, max_length=8)]
    summary: str
    disposition: Literal["combine", "resolve_conflict"]
    review_note: str

    @model_validator(mode="after")
    def validate_summary(self):
        if len({ref.memory_id for ref in self.sources}) != len(self.sources):
            raise ValueError("consolidation sources must be distinct")
        for value, limit in ((self.summary, MAX_CONTENT_BYTES), (self.review_note, 240)):
            if not _check_text(value, max_bytes=limit, what="consolidation text").strip():
                raise ValueError("consolidation text must be nonempty")
        return self
