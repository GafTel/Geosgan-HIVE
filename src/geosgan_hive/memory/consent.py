"""A personally held, time-limited note requested with explicit consent."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .contracts import _check_text


class SensitiveNoteRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    content: str
    ttl_seconds: Annotated[int, Field(strict=True, ge=60, le=7 * 86400)]
    consent: Literal["store-local-plaintext-until-expiry"]

    @field_validator("content")
    @classmethod
    def validate_content(cls, value: str) -> str:
        value = _check_text(value, max_bytes=4096, what="sensitive note")
        if not value.strip():
            raise ValueError("sensitive note must contain text")
        return value
