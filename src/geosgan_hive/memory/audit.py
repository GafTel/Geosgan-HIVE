"""M1 memory audit contracts (pure, no database).

Bounded audit events for memory operations. An audit event records ACTOR
identity, operation, scope, OUTCOME, relevant identifiers and integrity
digests — and NEVER raw memory content, credentials or full prompts.

Outcomes distinguish:
- ALLOWED           — policy allowed and the operation proceeded
- DENIED            — policy (authorization) denied the operation
- VALIDATION_FAILED — contract validation rejected the input (not an authz
  decision; do not conflate them in metrics/alerts)

`detail` is bounded (<= MAX_AUDIT_DETAIL_BYTES UTF-8 bytes), control-char
free, and passed through the existing `redact_secrets` best-effort redactor.
Regex redaction CANNOT detect every secret — it is a mitigation, not a
boundary; callers must never put raw content into detail at all.
"""

from __future__ import annotations

import re
from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, field_validator

from .contracts import MEMORY_ID_PATTERN, PRINCIPAL_ID_PATTERN, _check_text
from .policy import MemoryPermission

#: bound on the free-text detail field
MAX_AUDIT_DETAIL_BYTES = 512

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
#: M3-A2: allowlisted structured reason codes. Free-text `detail` is secondary;
#: query text, memory content, credentials and exception payloads must NEVER be
#: placed in audit records — only these codes plus a bounded redacted detail.
AUDIT_REASON_CODES = frozenset({
    "unspecified", "ok", "created", "updated", "deleted", "archived", "forgotten",
    "expired", "policy_denied", "invalid_input", "mint_refused", "quota_exceeded",
    "revision_conflict", "invalid_transition", "not_active", "not_retrievable",
    "corruption_fail_closed", "credential_refused", "search", "rebuild_index",
    "combine", "resolve_conflict", "exported",
    "index_inconsistent", "derived_source_removed",
})
_REASON_CODE_RE = re.compile(r"^[a-z0-9_]{1,64}$")


class MemoryAuditOutcome(StrEnum):
    ALLOWED = "allowed"
    DENIED = "denied"
    VALIDATION_FAILED = "validation_failed"


class MemoryAuditEvent(BaseModel):
    """One bounded audit event. extra=forbid, frozen."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    occurred_at: str
    op: MemoryPermission
    actor: str                       # stable principal id (never a token digest)
    outcome: MemoryAuditOutcome
    scope: str = "global"            # project id, "global", or "memory:<id>"
    reason_code: str = "unspecified"  # structured code, preferred over detail text
    memory_id: str | None = None
    integrity_sha256: str | None = None
    detail: str = ""                 # bounded, redacted; NEVER raw content

    @field_validator("actor")
    @classmethod
    def _actor_ok(cls, v: str) -> str:
        if not PRINCIPAL_ID_PATTERN.match(v or ""):
            raise ValueError("actor must be a stable principal id (kind:name)")
        return v

    @field_validator("memory_id")
    @classmethod
    def _mid_ok(cls, v):
        if v is not None and not MEMORY_ID_PATTERN.match(v):
            raise ValueError("invalid memory_id in audit event")
        return v

    @field_validator("integrity_sha256")
    @classmethod
    def _sha_ok(cls, v):
        if v is not None and not _SHA256_RE.match(v):
            raise ValueError("integrity_sha256 must be 64 hex chars")
        return v

    @field_validator("scope")
    @classmethod
    def _scope_ok(cls, v: str) -> str:
        return _check_text(v, max_bytes=128, what="scope")

    @field_validator("reason_code")
    @classmethod
    def _reason_ok(cls, v: str) -> str:
        if not _REASON_CODE_RE.match(v or ""):
            raise ValueError("reason_code must be 1-64 chars of [a-z0-9_]")
        if v not in AUDIT_REASON_CODES:
            raise ValueError(f"reason_code {v!r} not in the allowlist")
        return v

    @field_validator("detail")
    @classmethod
    def _detail_ok(cls, v: str) -> str:
        return _check_text(v, max_bytes=MAX_AUDIT_DETAIL_BYTES, what="audit detail")


def build_audit_event(
    *,
    now: datetime,
    op: MemoryPermission,
    actor: str,
    outcome: MemoryAuditOutcome,
    scope: str = "global",
    reason_code: str = "unspecified",
    memory_id: str | None = None,
    integrity_sha256: str | None = None,
    detail: str = "",
) -> MemoryAuditEvent:
    """Build a bounded audit event. `detail` is passed through the existing
    `redact_secrets` utility (best-effort regex redaction — cannot catch every
    secret shape) and bounded; raw memory content/credentials must never be
    placed here by callers."""
    from ..tool_gateway import redact_secrets  # lazy: same package, no new deps

    if not isinstance(detail, str):
        raise ValueError("detail must be a string")
    redacted = redact_secrets(detail)
    return MemoryAuditEvent(
        occurred_at=now.isoformat(),
        op=op,
        actor=actor,
        outcome=outcome,
        scope=scope,
        reason_code=reason_code,
        memory_id=memory_id,
        integrity_sha256=integrity_sha256,
        detail=redacted,
    )
