"""Portable, bounded data format for explicit local memory export and import."""

from datetime import datetime
from typing import Annotated, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

from .contracts import (
    MAX_CONTENT_BYTES,
    MemoryType,
    RetentionPolicy,
    _check_text,
)

MAX_TRANSFER_BYTES = 512 * 1024
MAX_TRANSFER_RECORDS = 25


class TransferRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    memory_type: Literal[
        MemoryType.CONVERSATIONAL, MemoryType.EPISODIC, MemoryType.SEMANTIC,
        MemoryType.PROJECT, MemoryType.PREFERENCE,
    ]
    content: str
    retention: RetentionPolicy
    expires_at: AwareDatetime | None = None
    source_digest: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]

    @model_validator(mode="after")
    def validate_transfer(self):
        _check_text(self.content, max_bytes=MAX_CONTENT_BYTES, what="transfer content")
        if (self.retention is RetentionPolicy.EXPIRING) != isinstance(self.expires_at, datetime):
            raise ValueError("expiring records require a timezone-aware expiration")
        return self


class MemoryTransfer(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    version: Literal[1] = 1
    records: Annotated[tuple[TransferRecord, ...], Field(min_length=1, max_length=25)]
