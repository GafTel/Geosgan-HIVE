"""M4 project contracts + pure deny-by-default project policy.

PURE contracts: no storage, no DB changes (schema v15 is proposed separately
and NOT implemented — see docs/persistent-memory-engine-m4.md §B). Project
identifiers are identifiers, never credentials. Ownership uses the STABLE
principal id (token rotation must not orphan projects). Membership is
deny-by-default via an injected trusted oracle, exactly like MemoryPolicy.
"""

from __future__ import annotations

import secrets
from collections.abc import Callable
from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .contracts import (
    PRINCIPAL_ID_PATTERN,
    PROJECT_ID_PATTERN,
    MemoryContractError,
    Principal,
    _check_text,
    canonical_json,
    integrity_digest,
)
from .policy import PolicyDecision, Role, role_for_principal

PROJECT_TITLE_MAX_BYTES = 200
PROJECT_DESC_MAX_BYTES = 4_000


def new_project_id() -> str:
    return "proj_" + secrets.token_hex(8)


class ProjectRole(StrEnum):
    OWNER = "owner"
    MEMBER = "member"
    VIEWER = "viewer"  # read-only


class ProjectStatus(StrEnum):
    ACTIVE = "active"
    ARCHIVED = "archived"


class ProjectSettings(BaseModel):
    """Operator/owner-configurable bounded project settings."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    memory_enabled: bool = False          # project-scoped memory opt-in
    consolidation_enabled: bool = False
    max_memories: int = Field(default=10_000, ge=1, le=1_000_000)
    max_memory_bytes: int = Field(default=50 * 1024 * 1024, ge=1024, le=2**31 - 1)
    retention_days: int | None = Field(default=None, ge=1, le=3650)


class ProjectMembership(BaseModel):
    """Trusted membership record (stored only after v15 authorization)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    principal_id: str
    project_id: str
    role: ProjectRole
    granted_by: str
    granted_at: str

    @field_validator("principal_id")
    @classmethod
    def _pid(cls, v):
        if not PRINCIPAL_ID_PATTERN.match(v or ""):
            raise ValueError("invalid principal id")
        return v

    @field_validator("project_id")
    @classmethod
    def _proj(cls, v):
        if not PROJECT_ID_PATTERN.match(v or ""):
            raise ValueError("invalid project id")
        return v


class ProjectRecordInput(BaseModel):
    """UNTRUSTED project creation/update input. No owner/role/status/id fields
    exist here — they cannot be forged."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    title: str
    description: str = ""
    settings: ProjectSettings = Field(default_factory=ProjectSettings)

    @field_validator("title")
    @classmethod
    def _title(cls, v):
        return _check_text(v, max_bytes=PROJECT_TITLE_MAX_BYTES, what="title")

    @field_validator("description")
    @classmethod
    def _desc(cls, v):
        return _check_text(v, max_bytes=PROJECT_DESC_MAX_BYTES, what="description")


class ProjectRecord(BaseModel):
    """Trusted project record. Built only via mint_project()."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    project_id: str
    owner: str                      # stable principal id
    status: ProjectStatus = ProjectStatus.ACTIVE
    title: str
    description: str
    settings_json: str
    revision: int = 1
    created_at: str
    updated_at: str
    integrity_sha256: str

    @field_validator("project_id")
    @classmethod
    def _pid(cls, v):
        if not PROJECT_ID_PATTERN.match(v or ""):
            raise ValueError("invalid project_id")
        return v

    @field_validator("owner")
    @classmethod
    def _owner(cls, v):
        Principal.parse(v)
        return v


def mint_project(*, actor: Principal, inp: ProjectRecordInput, now: datetime,
                 project_id: str | None = None) -> ProjectRecord:
    """The ONLY way to build a trusted project record: owner = actor (stable
    principal), status starts ACTIVE, revision 1, canonical digest."""
    fields = {
        "project_id": project_id or new_project_id(),
        "owner": actor.id,
        "status": ProjectStatus.ACTIVE.value,
        "title": inp.title,
        "description": inp.description,
        "settings_json": canonical_json(inp.settings.model_dump(mode="json")),
        "revision": 1,
        "created_at": now.isoformat(),
        "updated_at": now.isoformat(),
    }
    return ProjectRecord(**fields, integrity_sha256=integrity_digest(fields))


def project_from_fields(fields: dict) -> ProjectRecord:
    """TRUSTED load path (M4B): verify the canonical integrity digest over the
    record fields FIRST (fail closed on mismatch/corruption), then construct.
    The digest proves INTEGRITY (bytes unchanged), never authenticity."""
    if not isinstance(fields, dict):
        raise MemoryContractError("fields must be a dict")
    digest = fields.get("integrity_sha256")
    if not isinstance(digest, str):
        raise MemoryContractError("missing integrity_sha256")
    recomputed = integrity_digest(
        {k: v for k, v in fields.items() if k != "integrity_sha256"})
    if not secrets.compare_digest(recomputed, digest):
        raise MemoryContractError(
            "integrity digest mismatch — project record corrupted; failing closed")
    return ProjectRecord(**fields)


# ---- limits -----------------------------------------------------------------------


class ProjectLimits(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    max_projects_per_principal: int = Field(default=50, ge=1, le=10_000)
    max_members_per_project: int = Field(default=100, ge=1, le=10_000)
    max_title_bytes: int = PROJECT_TITLE_MAX_BYTES
    max_description_bytes: int = PROJECT_DESC_MAX_BYTES


# ---- pure deny-by-default policy ----------------------------------------------------

#: membership oracle: (principal_id, project_id) -> ProjectRole | None
ProjectRoleFn = Callable[[str, str], ProjectRole | None]


class ProjectOperation(StrEnum):
    CREATE = "create"
    READ = "read"
    LIST = "list"
    UPDATE = "update"
    ARCHIVE = "archive"
    MANAGE_MEMBERS = "manage_members"
    DELETE = "delete"


class ProjectPolicy:
    """Pure deny-by-default. Content-blind; never trusts caller-supplied roles
    or membership flags — membership comes only from the trusted oracle."""

    def allows(
        self,
        role: Role,
        principal: Principal,
        op: ProjectOperation,
        *,
        project: ProjectRecord | None = None,
        project_role_fn: ProjectRoleFn | None = None,
    ) -> PolicyDecision:
        deny = lambda why: PolicyDecision(allow=False, reason=why)  # noqa: E731
        allow = lambda why: PolicyDecision(allow=True, reason=why)  # noqa: E731
        if not isinstance(principal, Principal) or not isinstance(op, ProjectOperation):
            return deny("invalid inputs")
        if role != role_for_principal(principal):
            return deny("role does not match principal kind")
        if role is Role.OPERATOR:
            return allow("operator role")
        if op is ProjectOperation.CREATE:
            return allow("any principal may create own projects")
        if project is None:
            return deny("operation requires a project")
        # object-level: caller must be owner or hold a membership via the oracle
        if project.owner == principal.id:
            return allow("owner")
        if project_role_fn is not None:
            try:
                mrole = project_role_fn(principal.id, project.project_id)
            except Exception:
                return deny("membership oracle failed closed")
            if mrole is None:
                return deny("not a member")
            if op is ProjectOperation.READ or op is ProjectOperation.LIST:
                return allow(f"member role {mrole.value}")
            if op is ProjectOperation.UPDATE and mrole is ProjectRole.OWNER:
                return allow("owner via membership")
            if op is ProjectOperation.ARCHIVE and mrole is ProjectRole.OWNER:
                return allow("owner via membership")
            return deny(f"role {mrole.value} may not {op.value}")
        return deny("not a member (no oracle)")
