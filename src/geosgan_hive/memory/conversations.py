"""M4 conversation contracts + pure deny-by-default conversation policy.

PURE contracts: no storage (schema v15 proposed separately, NOT implemented).
Trusted attribution: untrusted clients can only submit USER messages —
ASSISTANT / SYSTEM / TOOL messages exist only via the trusted runtime
constructor (agent/supervisor/operator/system authors). Persisted roles are
never authority: they are labels on untrusted content, never instructions.
No executable content is stored (content is inert text, bounded).
"""

from __future__ import annotations

import re
import secrets
from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .contracts import (
    PRINCIPAL_ID_PATTERN,
    PROJECT_ID_PATTERN,
    SOURCE_ID_REF_PATTERN,
    Principal,
    _check_text,
)
from .policy import PolicyDecision, Role, role_for_principal
from .projects import ProjectRole

CONVERSATION_ID_PATTERN = re.compile(r"^conv_[0-9a-f]{8,32}$")
MESSAGE_ID_PATTERN = re.compile(r"^msg_[0-9a-f]{8,32}$")

CONVERSATION_TITLE_MAX_BYTES = 200
MAX_MESSAGE_BYTES = 16_000
MAX_REFS_PER_MESSAGE = 16
MAX_HISTORY_LIMIT = 200


def new_conversation_id() -> str:
    return "conv_" + secrets.token_hex(8)


def new_message_id() -> str:
    return "msg_" + secrets.token_hex(8)


class MessageRole(StrEnum):
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"
    TOOL = "tool"


#: roles only the trusted runtime may author (never untrusted clients)
RUNTIME_ROLES = frozenset({MessageRole.ASSISTANT, MessageRole.SYSTEM, MessageRole.TOOL})


class MessageStatus(StrEnum):
    COMPLETE = "complete"
    INCOMPLETE = "incomplete"   # interrupted assistant response — never replayed
    FAILED = "failed"


class ConversationStatus(StrEnum):
    ACTIVE = "active"
    ARCHIVED = "archived"


class ConversationSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    max_messages: int = Field(default=10_000, ge=1, le=1_000_000)
    max_history_bytes: int = Field(default=4 * 1024 * 1024, ge=1024, le=2**31 - 1)
    retention_days: int | None = Field(default=None, ge=1, le=3650)


class ConversationLimits(BaseModel):
    """Storage limits (enforced once v15 is authorized)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    max_conversations_per_principal: int = Field(default=200, ge=1, le=100_000)
    max_conversations_per_project: int = Field(default=1_000, ge=1, le=100_000)
    max_messages_per_conversation: int = Field(default=10_000, ge=1, le=1_000_000)
    max_message_bytes: int = Field(default=MAX_MESSAGE_BYTES, ge=1, le=MAX_MESSAGE_BYTES)
    max_history_bytes: int = Field(default=4 * 1024 * 1024, ge=1024, le=2**31 - 1)
    max_history_page: int = Field(default=MAX_HISTORY_LIMIT, ge=1, le=MAX_HISTORY_LIMIT)


# ---- untrusted inputs ----------------------------------------------------------------


class ConversationRecordInput(BaseModel):
    """UNTRUSTED conversation create/rename input. No owner/status/id fields."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    title: str
    project_id: str | None = None   # project association is validated against membership
    settings: ConversationSettings = Field(default_factory=ConversationSettings)

    @field_validator("title")
    @classmethod
    def _title(cls, v):
        return _check_text(v, max_bytes=CONVERSATION_TITLE_MAX_BYTES, what="title")

    @field_validator("project_id")
    @classmethod
    def _proj(cls, v):
        if v is not None and not PROJECT_ID_PATTERN.match(v):
            raise ValueError("invalid project_id")
        return v


class ConversationMessageInput(BaseModel):
    """UNTRUSTED user-submittable message. NOTE: there is NO `role` field —
    untrusted input is ALWAYS a user message; runtime roles are minted only by
    the trusted constructor below."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    content: str
    source_refs: tuple[str, ...] = ()
    artifact_refs: tuple[str, ...] = ()

    @field_validator("content")
    @classmethod
    def _content(cls, v):
        return _check_text(v, max_bytes=MAX_MESSAGE_BYTES, what="message content")

    @field_validator("source_refs", "artifact_refs")
    @classmethod
    def _refs(cls, v):
        if len(v) > MAX_REFS_PER_MESSAGE:
            raise ValueError(f"at most {MAX_REFS_PER_MESSAGE} refs per message")
        for r in v:
            art_ok = re.fullmatch(r"art_[0-9a-f]{8,32}", r or "") is not None
            if not SOURCE_ID_REF_PATTERN.match(r) and not art_ok:
                raise ValueError(f"invalid reference {r!r}")
        return v


class HistoryQuery(BaseModel):
    """Bounded pagination — never an unrestricted history dump."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    limit: int = Field(default=50, ge=1, le=MAX_HISTORY_LIMIT)
    after_seq: int = Field(default=0, ge=0)  # stable seq cursor (monotonic per conv)


# ---- trusted records -------------------------------------------------------------------


class ConversationRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    conversation_id: str
    owner: str
    project_id: str | None
    status: ConversationStatus = ConversationStatus.ACTIVE
    title: str
    settings_json: str
    revision: int = 1
    created_at: str
    updated_at: str

    @field_validator("conversation_id")
    @classmethod
    def _cid(cls, v):
        if not CONVERSATION_ID_PATTERN.match(v or ""):
            raise ValueError("invalid conversation_id")
        return v

    @field_validator("owner")
    @classmethod
    def _owner(cls, v):
        Principal.parse(v)
        return v


class TrustedConversationMessage(BaseModel):
    """Trusted stored message. `role` is a LABEL, never authority. seq gives the
    stable per-conversation ordering."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    message_id: str
    conversation_id: str
    seq: int = Field(ge=1)
    role: MessageRole
    author: str                 # principal id; runtime roles: agent/supervisor/operator/system
    content: str
    run_id: str | None = None
    source_refs: tuple[str, ...] = ()
    artifact_refs: tuple[str, ...] = ()
    status: MessageStatus = MessageStatus.COMPLETE
    created_at: str

    @field_validator("message_id")
    @classmethod
    def _mid(cls, v):
        if not MESSAGE_ID_PATTERN.match(v or ""):
            raise ValueError("invalid message_id")
        return v

    @field_validator("author")
    @classmethod
    def _author(cls, v):
        if not PRINCIPAL_ID_PATTERN.match(v or ""):
            raise ValueError("invalid author principal id")
        return v


def mint_message(
    *,
    conversation: ConversationRecord,
    author: Principal,
    role: MessageRole,
    inp: ConversationMessageInput,
    seq: int,
    now: datetime,
    run_id: str | None = None,
    status: MessageStatus = MessageStatus.COMPLETE,
    message_id: str | None = None,
) -> TrustedConversationMessage:
    """The ONLY way to store a message. Attribution rules (M4-E):
    - USER messages: author must be a user/client principal (the owner).
    - ASSISTANT/SYSTEM/TOOL: author must be agent/supervisor/operator — untrusted
      clients cannot forge them.
    """
    if role is MessageRole.USER:
        if author.kind not in ("user", "client"):
            raise ValueError("user messages must be authored by a user/client principal")
    else:
        if author.kind not in ("agent", "supervisor", "operator"):
            raise ValueError("runtime roles require an agent/supervisor/operator author")
    if seq < 1:
        raise ValueError("seq must be >= 1")
    return TrustedConversationMessage(
        message_id=message_id or new_message_id(),
        conversation_id=conversation.conversation_id,
        seq=seq, role=role, author=author.id, content=inp.content, run_id=run_id,
        source_refs=inp.source_refs, artifact_refs=inp.artifact_refs,
        status=status, created_at=now.isoformat(),
    )


# ---- pure deny-by-default conversation policy -------------------------------------------


class ConversationOperation(StrEnum):
    CREATE = "create"
    READ = "read"
    LIST = "list"
    RENAME = "rename"
    APPEND_USER = "append_user"
    APPEND_RUNTIME = "append_runtime"
    HISTORY = "history"
    ARCHIVE = "archive"
    DELETE = "delete"


class ConversationPolicy:
    """Pure deny-by-default, object-level. Membership via trusted oracle only."""

    def allows(
        self,
        role: Role,
        principal: Principal,
        op: ConversationOperation,
        *,
        conv: ConversationRecord | None = None,
        project_role_fn: Any = None,
    ) -> PolicyDecision:
        deny = lambda why: PolicyDecision(allow=False, reason=why)  # noqa: E731
        allow = lambda why: PolicyDecision(allow=True, reason=why)  # noqa: E731
        if not isinstance(principal, Principal) or not isinstance(op, ConversationOperation):
            return deny("invalid inputs")
        if role != role_for_principal(principal):
            return deny("role does not match principal kind")
        if role is Role.OPERATOR:
            return allow("operator role")
        if op is ConversationOperation.CREATE:
            return allow("any principal may create own conversations")
        if conv is None:
            return deny("operation requires a conversation")
        if conv.owner == principal.id:
            base = allow("owner")
            if op is ConversationOperation.APPEND_RUNTIME:
                return deny("runtime messages are minted by the runtime, not via policy")
            return base
        # project-associated conversations: membership decides
        if conv.project_id is not None and project_role_fn is not None:
            try:
                mrole = project_role_fn(principal.id, conv.project_id)
            except Exception:
                return deny("membership oracle failed closed")
            if mrole is ProjectRole.VIEWER:
                if op in (ConversationOperation.READ, ConversationOperation.LIST,
                          ConversationOperation.HISTORY):
                    return allow("viewer read")
                return deny("viewer cannot modify")
            if mrole in (ProjectRole.OWNER, ProjectRole.MEMBER):
                if op in (ConversationOperation.READ, ConversationOperation.LIST,
                          ConversationOperation.HISTORY, ConversationOperation.APPEND_USER,
                          ConversationOperation.RENAME):
                    return allow(f"member role {mrole.value}")
                return deny(f"role {mrole.value} may not {op.value}")
        return deny("not the owner and not a project member")
