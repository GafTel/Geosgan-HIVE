"""M1 strict memory contracts.

Two layers, never mixed:
- `MemoryRecordInput` — UNTRUSTED caller/agent input. It can NEVER carry
  ownership, trusted origin, operator approval, trust elevation, consent,
  permissions or retrieval eligibility.
- `TrustedMemoryRecord` — internal trusted record, built ONLY via
  `mint_trusted_record()` with a validated actor Principal and an explicit
  origin mapping. Ownership uses a STABLE principal id (never a bearer-token
  digest — token rotation must not orphan or transfer memories).

Integrity: canonical JSON serialization + sha256. A digest proves INTEGRITY
(unchanged bytes), never authenticity — see M0 corrections.
"""

from __future__ import annotations

import contextvars
import hashlib
import json
import re
import secrets
from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class MemoryContractError(ValueError):
    """Contract violation (forged trusted fields, guarded deserialization, ...)."""


#: M2-A guard: True only inside mint_trusted_record()/trusted_record_from_fields().
#: Blocks ACCIDENTAL untrusted deserialization of TrustedMemoryRecord (API JSON,
#: model output, ...). Honest boundary: arbitrary TRUSTED Python code can always
#: bypass this — no constructor-level isolation from trusted code is claimed.
_MINTING: contextvars.ContextVar[bool] = contextvars.ContextVar("_minting", default=False)

# ---- identifiers ---------------------------------------------------------------

MEMORY_ID_PATTERN = re.compile(r"^mem_[0-9a-f]{16,64}$")
#: stable principal id — independent of bearer-token digests (session creds)
PRINCIPAL_ID_PATTERN = re.compile(r"^(operator|user|agent|supervisor|client):[A-Za-z0-9_.-]{1,64}$")
PROJECT_ID_PATTERN = re.compile(r"^(proj_[0-9a-f]{8,32}|global)$")
SOURCE_ID_REF_PATTERN = re.compile(r"^src_[0-9a-f]{8,32}$")


def new_memory_id() -> str:
    return "mem_" + secrets.token_hex(8)


# ---- enums -----------------------------------------------------------------------

class MemoryType(StrEnum):
    WORKING = "working"              # temporary only — never persisted long-term
    CONVERSATIONAL = "conversational"
    EPISODIC = "episodic"
    SEMANTIC = "semantic"
    PROCEDURAL = "procedural"        # NON-EXECUTABLE by contract
    PROJECT = "project"
    PREFERENCE = "preference"        # user-editable only; never inferred-persisted


class MemoryOrigin(StrEnum):
    USER = "user"                    # user-provided fact
    AGENT_SUMMARY = "agent_summary"  # model-generated — UNVERIFIED
    INFERRED = "inferred"            # inferred — UNVERIFIED, consent-gated
    EXTERNAL_SOURCE = "external_source"  # backed by a verified source ref
    SYSTEM = "system"


class Sensitivity(StrEnum):
    INTERNAL = "internal"
    SENSITIVE = "sensitive"          # requires trusted explicit consent (M2+)


class Trust(StrEnum):
    UNVERIFIED = "unverified"        # model-generated / inferred
    USER_PROVIDED = "user_provided"
    OPERATOR_APPROVED = "operator_approved"
    SOURCE_VERIFIED = "source_verified"  # provenance/integrity only — NOT factual truth


class RetentionPolicy(StrEnum):
    PROJECT = "project"              # lives while the project lives
    EXPIRING = "expiring"            # expires_at required
    PERMANENT = "permanent"          # explicit user choice; still deletable


class LifecycleState(StrEnum):
    """Lifecycle states (defined here so contracts can embed them without a
    circular import; re-exported by lifecycle.py)."""

    ACTIVE = "active"
    ARCHIVED = "archived"
    FORGOTTEN = "forgotten"
    DELETED = "deleted"
    EXPIRED = "expired"


# ---- stable principal identity -----------------------------------------------------

class Principal(BaseModel):
    """Stable owner identity. Kind + stable name. Bearer-token digests are
    session authenticators ONLY and must never be used as ownership."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: str = Field(pattern=r"^(operator|user|agent|supervisor|client)$")
    name: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_.-]{1,64}$")

    @property
    def id(self) -> str:
        return f"{self.kind}:{self.name}"

    @field_validator("kind")
    @classmethod
    def _kind_ok(cls, v: str) -> str:
        return v

    @classmethod
    def parse(cls, pid: str) -> Principal:
        if not PRINCIPAL_ID_PATTERN.match(pid or ""):
            raise ValueError(f"invalid principal id {pid!r}")
        kind, _, name = pid.partition(":")
        return cls(kind=kind, name=name)


# ---- bounds ------------------------------------------------------------------------

MAX_CONTENT_BYTES = 4_000          # bounded textual summary (UTF-8 bytes)
MAX_PROVENANCE_BYTES = 2_048       # structured metadata
MAX_METADATA_DEPTH = 4
MAX_METADATA_ITEMS = 32
_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def _check_text(value: str, *, max_bytes: int, what: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{what} must be a string")
    if any(0xD800 <= ord(c) <= 0xDFFF for c in value):
        raise ValueError(f"{what} contains invalid unicode (surrogates)")
    if _CONTROL_CHARS.search(value):
        raise ValueError(f"{what} contains control characters")
    if len(value.encode("utf-8")) > max_bytes:
        raise ValueError(f"{what} exceeds {max_bytes} UTF-8 bytes")
    return value


def _check_metadata(obj: Any, *, depth: int = 0) -> None:
    if depth > MAX_METADATA_DEPTH:
        raise ValueError(f"metadata nesting exceeds depth {MAX_METADATA_DEPTH}")
    if isinstance(obj, dict):
        if len(obj) > MAX_METADATA_ITEMS:
            raise ValueError(f"metadata object exceeds {MAX_METADATA_ITEMS} keys")
        for k, v in obj.items():
            if not isinstance(k, str) or len(k) > 128:
                raise ValueError("metadata keys must be short strings")
            _check_metadata(v, depth=depth + 1)
    elif isinstance(obj, (list, tuple)):
        if len(obj) > MAX_METADATA_ITEMS:
            raise ValueError(f"metadata collection exceeds {MAX_METADATA_ITEMS} items")
        for v in obj:
            _check_metadata(v, depth=depth + 1)
    elif obj is not None and not isinstance(obj, (str, int, float, bool)):
        raise ValueError(f"metadata value of type {type(obj).__name__} not allowed")


# ---- untrusted input contract -------------------------------------------------------

class MemoryRecordInput(BaseModel):
    """UNTRUSTED caller/agent input. extra=forbid. Fields that only a trusted
    constructor may set (owner, origin trust, consent, permissions, retrieval
    eligibility) are ABSENT by design — their presence is a validation error."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    memory_type: MemoryType
    content: str | None = None       # bounded textual summary
    source_ref: str | None = None    # OR a safe source reference (src_...)
    project_id: str | None = Field(default=None, pattern=PROJECT_ID_PATTERN)
    sensitivity: Sensitivity = Sensitivity.INTERNAL
    retention: RetentionPolicy = RetentionPolicy.PROJECT
    expires_in_seconds: int | None = Field(default=None, ge=1, le=10 * 365 * 86400)
    provenance: dict[str, Any] = Field(default_factory=dict)

    @field_validator("content")
    @classmethod
    def _content_ok(cls, v):
        if v is not None:
            return _check_text(v, max_bytes=MAX_CONTENT_BYTES, what="content")
        return v

    @field_validator("source_ref")
    @classmethod
    def _ref_ok(cls, v):
        if v is not None and not SOURCE_ID_REF_PATTERN.match(v):
            raise ValueError("source_ref must be a src_<hex> source id")
        return v

    @field_validator("provenance")
    @classmethod
    def _prov_ok(cls, v):
        _check_metadata(v)
        blob = json.dumps(v, ensure_ascii=False, default=str)
        _check_text(blob, max_bytes=MAX_PROVENANCE_BYTES, what="provenance")
        return v

    @model_validator(mode="after")
    def _combinations(self):
        if self.memory_type is MemoryType.WORKING:
            raise ValueError("working memory is temporary and must not be "
                             "persisted as long-term memory")
        if self.content is None and self.source_ref is None:
            raise ValueError("a memory needs content or a source_ref")
        if self.content is not None and self.source_ref is not None:
            raise ValueError("content and source_ref are alternatives — set one, "
                             "not both (raw documents are never stored)")
        if self.retention is RetentionPolicy.EXPIRING and self.expires_in_seconds is None:
            raise ValueError("retention=expiring requires expires_in_seconds")
        if self.retention is not RetentionPolicy.EXPIRING and self.expires_in_seconds is not None:
            raise ValueError("expires_in_seconds only valid with retention=expiring")
        if self.sensitivity is Sensitivity.SENSITIVE:
            # M1: persistent SENSITIVE writes are not implemented; the trusted
            # constructor refuses them until consent is bound (M7)
            raise ValueError("sensitive memory persistence is not enabled in M1")
        return self


# ---- trusted internal record ---------------------------------------------------------

class TrustedMemoryRecord(BaseModel):
    """Trusted internal memory record. Construct ONLY via mint_trusted_record()
    or trusted_record_from_fields() (digest-verified load).

    M2-A guards: model_validate / model_construct are REFUSED outside the mint
    context, and model_copy is refused entirely (a frozen trusted record is
    never mutated by copy — use lifecycle.prepare_update). All nested payload
    fields are immutable scalars/strings (provenance is stored as canonical
    JSON text), so the frozen contract cannot hold mutable nested structures
    that would invalidate the integrity digest.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    memory_id: str
    owner: str                      # STABLE principal id (Principal.id)
    project_id: str | None
    memory_type: MemoryType
    state: LifecycleState = LifecycleState.ACTIVE
    origin: MemoryOrigin
    trust: Trust
    sensitivity: Sensitivity
    retention: RetentionPolicy
    content: str | None
    source_ref: str | None
    provenance_json: str
    created_at: str
    updated_at: str
    expires_at: str | None
    revision: int = 1
    parent_id: str | None = None
    retrievable: bool
    integrity_sha256: str

    @field_validator("memory_id")
    @classmethod
    def _mid(cls, v):
        if not MEMORY_ID_PATTERN.match(v or ""):
            raise ValueError("invalid memory_id")
        return v

    @field_validator("owner")
    @classmethod
    def _owner(cls, v):
        Principal.parse(v)  # raises on invalid
        return v

    @field_validator("integrity_sha256")
    @classmethod
    def _sha(cls, v):
        if not re.fullmatch(r"[0-9a-f]{64}", v or ""):
            raise ValueError("integrity_sha256 must be 64 hex chars")
        return v

    @field_validator("state")
    @classmethod
    def _state(cls, v):
        return LifecycleState(v)

    def __init__(self, **data: Any) -> None:
        # pydantic Model(**data) bypasses the model_validate override — guard
        # direct construction too; only mint paths set _MINTING
        if not _MINTING.get():
            raise MemoryContractError(
                "TrustedMemoryRecord cannot be constructed from untrusted data; "
                "use mint_trusted_record() or trusted_record_from_fields()"
            )
        super().__init__(**data)

    @classmethod
    def model_validate(cls, obj: Any, **kw: Any) -> TrustedMemoryRecord:
        if not _MINTING.get():
            raise MemoryContractError(
                "TrustedMemoryRecord cannot be deserialized from untrusted data; "
                "use mint_trusted_record() or trusted_record_from_fields()"
            )
        return super().model_validate(obj, **kw)

    @classmethod
    def model_validate_json(cls, data: str | bytes, **kw: Any) -> TrustedMemoryRecord:
        if not _MINTING.get():
            raise MemoryContractError(
                "TrustedMemoryRecord cannot be deserialized from untrusted JSON; "
                "use mint_trusted_record() or trusted_record_from_fields()"
            )
        return super().model_validate_json(data, **kw)

    @classmethod
    def model_construct(cls, *args: Any, **kw: Any) -> TrustedMemoryRecord:
        if not _MINTING.get():
            raise MemoryContractError(
                "TrustedMemoryRecord cannot be constructed unvalidated; "
                "use mint_trusted_record() or trusted_record_from_fields()"
            )
        return super().model_construct(*args, **kw)

    def model_copy(self, *, update: dict | None = None, deep: bool = False) -> TrustedMemoryRecord:
        raise MemoryContractError(
            "frozen trusted records are never copied with updates; "
            "use lifecycle.prepare_update() for a new revision"
        )


def canonical_json(obj: Any) -> str:
    """Canonical serialization: sorted keys, compact separators, UTF-8 text."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False)


def integrity_digest(record_fields: dict[str, Any]) -> str:
    """Deterministic integrity digest over the canonical record fields.
    Proves INTEGRITY (bytes unchanged), never authenticity."""
    return hashlib.sha256(canonical_json(record_fields).encode("utf-8")).hexdigest()


def mint_trusted_record(*, actor: Principal, inp: MemoryRecordInput,
                        memory_id: str | None = None, now: datetime,
                        origin: MemoryOrigin, trust: Trust,
                        retrievable: bool) -> TrustedMemoryRecord:
    """The ONLY way to build a trusted record. Caller-supplied owner/origin/
    trust/consent/permissions/eligibility do not exist on the input type, so
    they cannot be forged here. Origin mapping is explicit:
    user actor -> USER/USER_PROVIDED; agents -> AGENT_SUMMARY/UNVERIFIED
    (suggest-only, policy layer blocks direct commits); source_ref implies
    EXTERNAL_SOURCE but trust stays UNVERIFIED unless the source registry
    verified it (M2+). Repetition NEVER raises trust."""
    if not isinstance(actor, Principal):
        raise ValueError("actor must be a Principal")
    if actor.kind in ("user", "client") and origin is not MemoryOrigin.USER:
        raise ValueError("user/client actors can only mint user-origin records")
    if actor.kind in ("agent", "supervisor") and origin not in (
            MemoryOrigin.AGENT_SUMMARY, MemoryOrigin.INFERRED):
        raise ValueError("agents cannot self-assign trusted origins")
    if trust in (Trust.OPERATOR_APPROVED, Trust.SOURCE_VERIFIED) \
            and actor.kind != "operator":
        raise ValueError("only the operator principal may mint elevated trust")
    if inp.memory_type is MemoryType.PROCEDURAL and actor.kind != "operator":
        raise ValueError("procedural memories are operator-only and non-executable")
    expires_at = None
    if inp.retention is RetentionPolicy.EXPIRING:
        from datetime import timedelta

        expires_at = (now + timedelta(seconds=inp.expires_in_seconds or 0)).isoformat()
    prov = canonical_json(inp.provenance)
    fields = {
        "memory_id": memory_id or new_memory_id(),
        "owner": actor.id,
        "project_id": inp.project_id,
        "memory_type": inp.memory_type.value,
        "state": LifecycleState.ACTIVE.value,
        "origin": origin.value,
        "trust": trust.value,
        "sensitivity": inp.sensitivity.value,
        "retention": inp.retention.value,
        "content": inp.content,
        "source_ref": inp.source_ref,
        "provenance_json": prov,
        "created_at": now.isoformat(),
        "updated_at": now.isoformat(),
        "expires_at": expires_at,
        "revision": 1,
        "parent_id": None,
        "retrievable": bool(retrievable),
    }
    digest = integrity_digest(fields)
    token = _MINTING.set(True)
    try:
        return TrustedMemoryRecord(**fields, integrity_sha256=digest)
    finally:
        _MINTING.reset(token)


def trusted_record_from_fields(fields: dict[str, Any]) -> TrustedMemoryRecord:
    """TRUSTED load path: verify the canonical integrity digest over the given
    fields FIRST (fail closed on mismatch/corruption), then construct under the
    mint guard. `fields` must contain every record field including
    integrity_sha256. Never accepts caller-forged trusted metadata: the digest
    must match the canonical serialization of the fields themselves."""
    if not isinstance(fields, dict):
        raise MemoryContractError("fields must be a dict")
    digest = fields.get("integrity_sha256")
    if not isinstance(digest, str):
        raise MemoryContractError("missing integrity_sha256")
    recomputed = integrity_digest({k: v for k, v in fields.items() if k != "integrity_sha256"})
    if not secrets.compare_digest(recomputed, digest):
        raise MemoryContractError("integrity digest mismatch — record corrupted; failing closed")
    token = _MINTING.set(True)
    try:
        return TrustedMemoryRecord.model_validate(fields)
    finally:
        _MINTING.reset(token)
