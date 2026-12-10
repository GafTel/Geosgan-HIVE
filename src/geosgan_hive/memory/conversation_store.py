"""M4B persistent CONVERSATION repository (schema v15).

Thin repository over the existing CheckpointStore SQLite infrastructure — no
parallel database engine. Conversation history is kept SEPARATE from long-term
memory (no automatic promotion of messages into memory records).

Trusted attribution (M4-E): untrusted callers can only append USER messages via
append_user_message (author must be a user/client principal). ASSISTANT/SYSTEM/
TOOL messages exist only via the trusted append_runtime_message entry point
(agent/supervisor/operator authors, bound to the initiating user principal —
an agent identity alone is never authorization, M4B-A2). Persisted roles are
descriptive labels, never instructions or authority. Sequence numbers are
allocated atomically by the repository inside BEGIN IMMEDIATE with
UNIQUE(conversation_id, seq); duplicate submissions collapse via
UNIQUE(conversation_id, idempotency_key). No automatic replay of uncertain
execution. Disabled by default.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import unicodedata
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from ..checkpoints import SCHEMA_VERSION, CheckpointStore
from .audit import MemoryAuditOutcome
from .context import MemoryActorContext
from .contracts import MemoryContractError, _check_text, canonical_json, integrity_digest
from .conversations import (
    IDEMPOTENCY_KEY_PATTERN,
    RUNTIME_ROLES,
    ConversationHistory,
    ConversationLimits,
    ConversationMessageInput,
    ConversationOperation,
    ConversationPolicy,
    ConversationRecord,
    ConversationRecordInput,
    ConversationSettings,
    ConversationStatus,
    HistoryQuery,
    MessageRole,
    MessageStatus,
    TrustedConversationMessage,
    conversation_from_fields,
    message_from_fields,
    mint_conversation,
    mint_message,
)
from .projects import ProjectRole, ProjectStatus
from .store import (
    MemoryConflictError,
    MemoryCorruptionError,
    MemoryDeniedError,
    MemoryDisabledError,
    MemoryError,
    MemoryNotFoundError,
    MemoryQuotaError,
    MemoryValidationError,
    _contains_secret,
    source_accessible,
)


def _escape_like(s: str) -> str:
    """Escape LIKE wildcards (the idempotency-key charset includes '_')."""
    return s.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _parse_iso(s: str) -> datetime:
    return datetime.fromisoformat(s)


#: bounded audit retention per table (metadata only, keep newest)
MAX_AUDIT_ROWS = 100_000
#: bounded list page
MAX_LIST_PAGE = 500

_CONV_COLS = ("conversation_id", "owner", "project_id", "status", "title",
              "settings_json", "revision", "created_at", "updated_at",
              "integrity_sha256")
_MSG_COLS = ("message_id", "conversation_id", "seq", "role", "author", "content",
             "run_id", "status", "created_at", "integrity_sha256")


MAX_ATTACHMENT_BYTES = 256 * 1024
MAX_ATTACHMENTS_PER_CONVERSATION = 8
MAX_ATTACHMENTS_PER_DATABASE = 256
_ATTACHMENT_FIELDS = "attachment_id, name, length(content) AS size, sha256, created_at"


class ConversationStore:
    """Durable conversation/message repository (schema v15). Disabled by default."""

    def __init__(
        self,
        path: str | None = None,
        *,
        store: CheckpointStore | None = None,
        enabled: bool = False,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
        limits: ConversationLimits | None = None,
    ) -> None:
        self._clock = clock
        self._limits = limits or ConversationLimits()
        self._policy = ConversationPolicy()
        self._lock = threading.RLock()
        self.enabled = bool(enabled)
        if store is not None and path is not None:
            raise ValueError("pass either path or store, not both")
        if store is not None:
            self.path = store.path
            self._conn = store._conn
            self._lock = store._lock  # share the store's lock: same connection
            self._owns_conn = False
        else:
            if path is None:
                raise ValueError("path or store required")
            self.path = str(path)
            self._conn = sqlite3.connect(self.path, check_same_thread=False)
            self._conn.row_factory = sqlite3.Row
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.execute("PRAGMA busy_timeout=5000")
            self._owns_conn = True
            self._require_v15()

    # ---- infrastructure -----------------------------------------------------

    def _require_v15(self) -> None:
        row = self._conn.execute(
            "SELECT value FROM meta WHERE key='schema_version'"
        ).fetchone()
        if row is None:
            raise MemoryError("no schema_version in meta — not a HIVE database")
        v = int(row["value"])
        if v > SCHEMA_VERSION:
            raise MemoryError(f"schema_version {v} > supported {SCHEMA_VERSION}")
        if v < SCHEMA_VERSION:
            raise MemoryError(
                f"schema_version {v} < {SCHEMA_VERSION}: open the database with "
                "CheckpointStore first so the v15 migration runs"
            )
        if not self._table_exists("conversations"):
            raise MemoryError(
                "conversation tables missing — open with CheckpointStore first")

    def _table_exists(self, name: str) -> bool:
        row = self._conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)
        ).fetchone()
        return row is not None

    def _now(self) -> datetime:
        return self._clock()

    def _now_iso(self) -> str:
        return self._now().isoformat()

    def _check_enabled(self) -> None:
        if not self.enabled:
            raise MemoryDisabledError(
                "conversation store is disabled by default; enable it explicitly"
            )

    @contextmanager
    def _read_txn(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            self._conn.execute("BEGIN DEFERRED")
            try:
                yield self._conn
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise

    @contextmanager
    def _txn(self) -> Iterator[sqlite3.Connection]:
        """One atomic BEGIN IMMEDIATE transaction; rollback on any error."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield self._conn
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise

    def close(self) -> None:
        if self._owns_conn:
            with self._lock:
                self._conn.close()

    # ---- audit + counters -----------------------------------------------------

    def _audit(
        self,
        conn: sqlite3.Connection,
        ctx: MemoryActorContext | None,
        op: str,
        outcome: MemoryAuditOutcome,
        reason_code: str,
        *,
        conversation_id: str | None = None,
        integrity_sha256: str | None = None,
        detail: str = "",
    ) -> None:
        actor = ctx.principal.id if ctx is not None else "system:conversation_store"
        conn.execute(
            "INSERT INTO conversation_audit (conversation_id, op, actor, outcome, "
            "reason_code, detail, integrity_sha256, at) VALUES (?,?,?,?,?,?,?,?)",
            (conversation_id, op, actor, outcome.value, reason_code,
             detail[:512], integrity_sha256, self._now_iso()),
        )
        conn.execute(
            "DELETE FROM conversation_audit WHERE seq <= "
            "(SELECT seq FROM conversation_audit ORDER BY seq DESC LIMIT 1 OFFSET ?)",
            (MAX_AUDIT_ROWS,),
        )

    @staticmethod
    def _bump(conn: sqlite3.Connection, key: str, delta: int) -> None:
        conn.execute(
            "INSERT INTO meta (key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value=CAST(value AS INTEGER)+?",
            (key, str(delta), delta),
        )

    @staticmethod
    def _meta_int(conn: sqlite3.Connection, key: str) -> int:
        row = conn.execute(
            "SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return int(row["value"]) if row is not None else 0

    # ---- authorization --------------------------------------------------------

    @staticmethod
    def _role_of(conn: sqlite3.Connection, principal_id: str,
                 project_id: str) -> ProjectRole | None:
        row = conn.execute(
            "SELECT role FROM project_members WHERE project_id=? AND principal_id=?",
            (project_id, principal_id),
        ).fetchone()
        return ProjectRole(row["role"]) if row is not None else None

    def _oracle(self, conn: sqlite3.Connection):
        return lambda p, proj: self._role_of(conn, p, proj)

    def _authorize(
        self,
        conn: sqlite3.Connection,
        ctx: MemoryActorContext,
        op: ConversationOperation,
        *,
        conv: ConversationRecord | None = None,
    ) -> None:
        if not isinstance(ctx, MemoryActorContext):
            raise MemoryDeniedError("untrusted_context",
                                    "ctx must be a MemoryActorContext")
        d = self._policy.allows(
            ctx.role, ctx.principal, op, conv=conv, project_role_fn=self._oracle(conn),
        )
        if not d.allow:
            self._audit(conn, ctx, op.value, MemoryAuditOutcome.DENIED,
                        "policy_denied",
                        conversation_id=conv.conversation_id if conv else None,
                        detail=d.reason[:512])
            raise MemoryDeniedError("policy_denied", d.reason)

    def _require_active_project(self, conn: sqlite3.Connection,
                                project_id: str) -> None:
        """Archived projects reject new conversations/messages (M4B)."""
        row = conn.execute(
            "SELECT status FROM projects WHERE project_id=?", (project_id,)
        ).fetchone()
        if row is None:
            raise MemoryNotFoundError(f"project {project_id!r} not found")
        if row["status"] != ProjectStatus.ACTIVE.value:
            raise MemoryValidationError("archived projects accept no new objects")

    def _authorize_runtime_append(
        self,
        conn: sqlite3.Connection,
        ctx: MemoryActorContext,
        conv: ConversationRecord,
        run_id: str | None,
        lease_generation: int | None = None,
    ) -> None:
        """Trusted runtime append (M4B-A2, M5-A4): operator always; agent/supervisor
        only when bound to the INITIATING user principal who owns the
        conversation (or holds owner/member on its project), and any run_id
        reference must point at an ACTIVE run durably owned by that initiator
        OR by the authoring runtime principal (the run's durable owner). When
        `lease_generation` is given (M5 trusted binding), the run's lease must
        still be live and at exactly that generation — a stale worker is
        refused at the persistence boundary. An agent identity alone is never
        authorization."""
        if ctx.role.value == "operator":
            return
        initiator = ctx.initiator
        if initiator is None:
            self._audit(conn, ctx, ConversationOperation.APPEND_RUNTIME.value,
                        MemoryAuditOutcome.DENIED, "policy_denied",
                        conversation_id=conv.conversation_id,
                        detail="runtime append requires the initiating user principal")
            raise MemoryDeniedError(
                "policy_denied", "agent/supervisor append requires an initiator")
        ok = conv.owner == initiator
        if not ok and conv.project_id is not None:
            mrole = self._role_of(conn, initiator, conv.project_id)
            ok = mrole in (ProjectRole.OWNER, ProjectRole.MEMBER)
        if not ok:
            self._audit(conn, ctx, ConversationOperation.APPEND_RUNTIME.value,
                        MemoryAuditOutcome.DENIED, "policy_denied",
                        conversation_id=conv.conversation_id,
                        detail="initiator has no access to this conversation")
            raise MemoryDeniedError("policy_denied", "initiator cannot access conversation")
        if run_id is not None:
            row = conn.execute(
                "SELECT owner, state, lease_expires_at, lease_generation FROM runs "
                "WHERE run_id=?", (run_id,)
            ).fetchone()
            # M5-A4: the run must be durably owned by the initiator OR by the
            # authoring runtime principal (orchestrator runs are owned by the
            # supervisor principal), and must still be in an active state
            if row is None or row["owner"] not in (initiator, ctx.principal.id):
                self._audit(conn, ctx, ConversationOperation.APPEND_RUNTIME.value,
                            MemoryAuditOutcome.DENIED, "invalid_input",
                            conversation_id=conv.conversation_id,
                            detail="run reference not durably owned by initiator/runtime")
                raise MemoryDeniedError(
                    "invalid_input", "run_id is not durably owned by the initiator "
                    "or the authoring runtime principal")
            if row["state"] not in ("running", "waiting_for_provider",
                                     "ready_to_resume"):
                self._audit(conn, ctx, ConversationOperation.APPEND_RUNTIME.value,
                            MemoryAuditOutcome.DENIED, "invalid_input",
                            conversation_id=conv.conversation_id,
                            detail="run is not active")
                raise MemoryDeniedError("invalid_input", "run is not active")
            if lease_generation is not None:
                exp = row["lease_expires_at"]
                live = exp is not None and _parse_iso(exp) > self._now()
                if int(row["lease_generation"]) != int(lease_generation) or not live:
                    self._audit(conn, ctx, ConversationOperation.APPEND_RUNTIME.value,
                                MemoryAuditOutcome.DENIED, "policy_denied",
                                conversation_id=conv.conversation_id,
                                detail="stale lease generation at persistence boundary")
                    raise MemoryDeniedError(
                        "policy_denied", "stale worker: lease generation moved or "
                        "expired — write refused")

    # ---- row mapping ----------------------------------------------------------

    def _load_conversation(self, conn: sqlite3.Connection,
                           conversation_id: str) -> ConversationRecord:
        row = conn.execute(
            "SELECT * FROM conversations WHERE conversation_id=?", (conversation_id,)
        ).fetchone()
        if row is None:
            raise MemoryNotFoundError(f"conversation {conversation_id!r} not found")
        fields = {c: row[c] for c in _CONV_COLS}
        try:
            return conversation_from_fields(fields)
        except MemoryContractError as e:
            raise MemoryCorruptionError(str(e)) from e

    def _msg_from_row(self, row: sqlite3.Row) -> TrustedConversationMessage:
        fields = {c: row[c] for c in _MSG_COLS}
        fields["source_refs"] = json.loads(row["source_refs_json"] or "[]")
        fields["artifact_refs"] = json.loads(row["artifact_refs_json"] or "[]")
        try:
            return message_from_fields(fields)
        except MemoryContractError as e:
            raise MemoryCorruptionError(str(e)) from e

    def _settings_of(self, conv: ConversationRecord) -> ConversationSettings:
        return ConversationSettings.model_validate(json.loads(conv.settings_json))

    def _refs_accessible(self, conn: sqlite3.Connection, ctx: MemoryActorContext,
                         refs: tuple[str, ...]) -> bool:
        """Source refs are provenance pointers validated against trusted
        ownership/scope (a valid identifier alone is not authorization)."""
        for r in refs:
            if not r.startswith("src_"):
                continue  # artifact refs are pattern-validated at the contract
            if not source_accessible(conn, r, ctx.principal.id, self._now()):
                return False
        return True

    # ---- public operations ----------------------------------------------------

    def create(self, ctx: MemoryActorContext,
               inp: ConversationRecordInput) -> ConversationRecord:
        self._check_enabled()
        if not isinstance(ctx, MemoryActorContext):
            raise MemoryDeniedError("untrusted_context",
                                    "ctx must be a MemoryActorContext")
        if _contains_secret(inp.title):
            with self._txn() as conn:
                self._audit(conn, ctx, ConversationOperation.CREATE.value,
                            MemoryAuditOutcome.VALIDATION_FAILED, "credential_refused")
            raise MemoryValidationError("credential-shaped content is refused")
        with self._txn() as conn:
            self._authorize(conn, ctx, ConversationOperation.CREATE)
            if inp.project_id is not None:
                # project association is validated against trusted membership:
                # owner/member may create project conversations, viewers may not
                self._require_active_project(conn, inp.project_id)
                proj_owner = conn.execute(
                    "SELECT owner FROM projects WHERE project_id=?",
                    (inp.project_id,)).fetchone()["owner"]
                mrole = (ProjectRole.OWNER if proj_owner == ctx.principal.id
                         else self._role_of(conn, ctx.principal.id, inp.project_id))
                if mrole not in (ProjectRole.OWNER, ProjectRole.MEMBER):
                    self._audit(conn, ctx, ConversationOperation.CREATE.value,
                                MemoryAuditOutcome.DENIED, "policy_denied",
                                detail="project membership required")
                    raise MemoryDeniedError(
                        "policy_denied", "project membership required to create "
                        "a project conversation")
                key = f"conv_count:proj:{inp.project_id}"
                cap = self._limits.max_conversations_per_project
            else:
                key = f"conv_count:{ctx.principal.id}"
                cap = self._limits.max_conversations_per_principal
            count = self._meta_int(conn, key)
            if count + 1 > cap:
                self._audit(conn, ctx, ConversationOperation.CREATE.value,
                            MemoryAuditOutcome.DENIED, "quota_exceeded",
                            detail="conversation quota")
                raise MemoryQuotaError("conversation quota exceeded")
            rec = mint_conversation(actor=ctx.principal, inp=inp, now=self._now())
            conn.execute(
                "INSERT INTO conversations (conversation_id, owner, project_id, status, "
                "title, settings_json, revision, created_at, updated_at, integrity_sha256) "
                "VALUES (?,?,?,?,?,?,?,?,?,?)",
                (rec.conversation_id, rec.owner, rec.project_id, rec.status.value,
                 rec.title, rec.settings_json, rec.revision, rec.created_at,
                 rec.updated_at, rec.integrity_sha256),
            )
            self._bump(conn, key, 1)
            self._audit(conn, ctx, ConversationOperation.CREATE.value,
                        MemoryAuditOutcome.ALLOWED, "created",
                        conversation_id=rec.conversation_id,
                        integrity_sha256=rec.integrity_sha256)
            return rec

    def get(self, ctx: MemoryActorContext,
            conversation_id: str) -> ConversationRecord | None:
        """Authorized get; None for missing OR unauthorized (no existence
        leak). Digest-verified."""
        self._check_enabled()
        with self._txn() as conn:
            try:
                rec = self._load_conversation(conn, conversation_id)
            except MemoryNotFoundError:
                return None
            d = self._policy.allows(
                ctx.role, ctx.principal, ConversationOperation.READ, conv=rec,
                project_role_fn=self._oracle(conn),
            )
            if not d.allow:
                self._audit(conn, ctx, ConversationOperation.READ.value,
                            MemoryAuditOutcome.DENIED, "policy_denied",
                            conversation_id=conversation_id, detail=d.reason[:512])
                return None
            return rec

    def list(
        self,
        ctx: MemoryActorContext,
        *,
        project_id: str | None = None,
        include_archived: bool = False,
        limit: int = 100,
        offset: int = 0,
    ) -> list[ConversationRecord]:
        """Bounded list. project_id given -> membership required (any role).
        Otherwise own conversations (operator: all)."""
        self._check_enabled()
        if not isinstance(ctx, MemoryActorContext):
            raise MemoryDeniedError("untrusted_context",
                                    "ctx must be a MemoryActorContext")
        limit = max(1, min(int(limit), MAX_LIST_PAGE))
        offset = max(0, int(offset))
        with self._read_txn() as conn:
            if project_id is not None:
                row = conn.execute(
                    "SELECT owner FROM projects WHERE project_id=?",
                    (project_id,)).fetchone()
                if row is None:
                    raise MemoryNotFoundError("project not found")
                is_owner = row["owner"] == ctx.principal.id
                mrole = self._role_of(conn, ctx.principal.id, project_id)
                if ctx.role.value != "operator" and not is_owner and mrole is None:
                    self._audit(conn, ctx, ConversationOperation.LIST.value,
                                MemoryAuditOutcome.DENIED, "policy_denied",
                                detail="not a project member")
                    raise MemoryDeniedError("policy_denied", "not a project member")
                where, params = "project_id=?", [project_id]
            elif ctx.role.value == "operator":
                where, params = "1=1", []
            else:
                where, params = "owner=?", [ctx.principal.id]
            if not include_archived:
                where = f"({where}) AND status='active'"
            rows = conn.execute(
                f"SELECT * FROM conversations WHERE {where} "
                "ORDER BY created_at DESC, conversation_id ASC LIMIT ? OFFSET ?",
                (*params, limit, offset),
            ).fetchall()
            out: list[ConversationRecord] = []
            for row in rows:
                fields = {c: row[c] for c in _CONV_COLS}
                try:
                    out.append(conversation_from_fields(fields))
                except MemoryContractError:
                    self._audit(conn, ctx, ConversationOperation.LIST.value,
                                MemoryAuditOutcome.DENIED, "corruption_fail_closed",
                                conversation_id=row["conversation_id"])
                    continue
            self._audit(conn, ctx, ConversationOperation.LIST.value,
                        MemoryAuditOutcome.ALLOWED, "ok")
            return out

    def _mutate(
        self,
        ctx: MemoryActorContext,
        conversation_id: str,
        op: ConversationOperation,
        *,
        title: str | None = None,
        settings: ConversationSettings | None = None,
        expected_revision: int,
        new_status: ConversationStatus | None = None,
    ) -> ConversationRecord:
        """Shared optimistic-revision mutation (rename/settings/archive)."""
        with self._txn() as conn:
            rec = self._load_conversation(conn, conversation_id)
            self._authorize(conn, ctx, op, conv=rec)
            if rec.status is not ConversationStatus.ACTIVE:
                self._audit(conn, ctx, op.value, MemoryAuditOutcome.DENIED,
                            "not_active", conversation_id=conversation_id)
                raise MemoryValidationError(
                    "archived conversations cannot be modified")
            new_title = rec.title if title is None else _check_text(
                title, max_bytes=200, what="title")
            new_settings = (rec.settings_json if settings is None
                            else canonical_json(settings.model_dump(mode="json")))
            if settings is not None and not isinstance(settings, ConversationSettings):
                new_settings = canonical_json(
                    ConversationSettings.model_validate(settings).model_dump(mode="json"))
            fields = {
                "conversation_id": rec.conversation_id, "owner": rec.owner,
                "project_id": rec.project_id,
                "status": (new_status or rec.status).value,
                "title": new_title, "settings_json": new_settings,
                "revision": rec.revision + 1, "created_at": rec.created_at,
                "updated_at": self._now_iso(),
            }
            new_rec = conversation_from_fields(
                {**fields, "integrity_sha256": integrity_digest(fields)})
            cur = conn.execute(
                "UPDATE conversations SET status=?, title=?, settings_json=?, "
                "revision=?, updated_at=?, integrity_sha256=? "
                "WHERE conversation_id=? AND revision=?",
                (new_rec.status.value, new_rec.title, new_rec.settings_json,
                 new_rec.revision, new_rec.updated_at, new_rec.integrity_sha256,
                 conversation_id, expected_revision),
            )
            if cur.rowcount == 0:
                self._audit(conn, ctx, op.value, MemoryAuditOutcome.DENIED,
                            "revision_conflict", conversation_id=conversation_id)
                raise MemoryConflictError(
                    "revision conflict: conversation changed concurrently")
            self._audit(conn, ctx, op.value, MemoryAuditOutcome.ALLOWED,
                        "archived" if new_status else "updated",
                        conversation_id=conversation_id,
                        integrity_sha256=new_rec.integrity_sha256)
            return new_rec

    def rename(self, ctx: MemoryActorContext, conversation_id: str, *,
               title: str, expected_revision: int) -> ConversationRecord:
        return self._mutate(ctx, conversation_id, ConversationOperation.RENAME,
                            title=title, expected_revision=expected_revision)

    def update_settings(self, ctx: MemoryActorContext, conversation_id: str, *,
                        settings: ConversationSettings,
                        expected_revision: int) -> ConversationRecord:
        return self._mutate(ctx, conversation_id, ConversationOperation.UPDATE,
                            settings=settings, expected_revision=expected_revision)

    def archive(self, ctx: MemoryActorContext, conversation_id: str, *,
                expected_revision: int) -> ConversationRecord:
        """Active -> archived (one-way in M4B; no destructive deletion)."""
        return self._mutate(ctx, conversation_id, ConversationOperation.ARCHIVE,
                            expected_revision=expected_revision,
                            new_status=ConversationStatus.ARCHIVED)

    def delete(self, ctx: MemoryActorContext, conversation_id: str, *,
               expected_revision: int) -> None:
        """Purge an archived conversation and its messages from live tables."""
        self._check_enabled()
        with self._txn() as conn:
            rec = self._load_conversation(conn, conversation_id)
            operation = ConversationOperation.DELETE
            self._authorize(conn, ctx, operation, conv=rec)
            if rec.revision != expected_revision or rec.status is not ConversationStatus.ARCHIVED:
                raise MemoryConflictError("archive the current conversation before deletion")
            active = conn.execute(
                "SELECT 1 FROM conversation_messages m JOIN runs r ON r.run_id=m.run_id "
                "WHERE m.conversation_id=? AND r.state IN "
                "('running','waiting_for_provider','ready_to_resume') LIMIT 1",
                (conversation_id,),
            ).fetchone()
            if active is not None:
                raise MemoryConflictError("conversation has an active or resumable run")
            conn.execute("DELETE FROM conversations WHERE conversation_id=?", (conversation_id,))
            key = (f"conv_count:proj:{rec.project_id}" if rec.project_id
                   else f"conv_count:{rec.owner}")
            self._bump(conn, key, -1)
            conn.execute("DELETE FROM meta WHERE key IN (?,?)",
                         (f"msg_count:{conversation_id}", f"hist_bytes:{conversation_id}"))
            self._audit(conn, ctx, operation.value, MemoryAuditOutcome.ALLOWED, "deleted",
                        conversation_id=conversation_id, integrity_sha256=rec.integrity_sha256)

    def _attachment_scope(
        self, conn: sqlite3.Connection, ctx: MemoryActorContext, conversation_id: str,
    ) -> ConversationRecord:
        conv = self._load_conversation(conn, conversation_id)
        if (ctx.principal.kind not in ("client", "user") or conv.owner != ctx.principal.id
                or (conv.project_id and self._role_of(conn, ctx.principal.id, conv.project_id)
                    is None)):
            raise MemoryDeniedError("policy_denied", "attachment requires conversation ownership")
        return conv

    def add_attachment(
        self, ctx: MemoryActorContext, conversation_id: str, name: str, content: bytes,
    ) -> dict[str, Any]:
        self._check_enabled()
        if (not name.strip() or name.strip() in (".", "..") or len(name.encode()) > 180
                or any(c in "/\\:" or unicodedata.category(c).startswith("C") for c in name)):
            raise MemoryValidationError("invalid attachment filename")
        if not 0 < len(content) <= MAX_ATTACHMENT_BYTES:
            raise MemoryValidationError("invalid attachment size")
        with self._txn() as conn:
            conv = self._attachment_scope(conn, ctx, conversation_id)
            if conv.status is not ConversationStatus.ACTIVE:
                raise MemoryDeniedError("policy_denied", "conversation is archived")
            if conv.project_id:
                self._require_active_project(conn, conv.project_id)
            count = conn.execute(
                "SELECT COUNT(*) FROM conversation_attachments WHERE conversation_id=?",
                (conversation_id,),
            ).fetchone()[0]
            total = conn.execute("SELECT COUNT(*) FROM conversation_attachments").fetchone()[0]
            if count >= MAX_ATTACHMENTS_PER_CONVERSATION or total >= MAX_ATTACHMENTS_PER_DATABASE:
                raise MemoryQuotaError("attachment quota exceeded")
            attachment_id = f"att_{uuid4().hex}"
            sha256 = hashlib.sha256(content).hexdigest()
            created_at = self._now_iso()
            conn.execute(
                "INSERT INTO conversation_attachments "
                "(attachment_id, conversation_id, name, content, sha256, created_at) "
                "VALUES (?,?,?,?,?,?)",
                (attachment_id, conversation_id, name, content, sha256, created_at),
            )
            self._audit(conn, ctx, "attachment_add", MemoryAuditOutcome.ALLOWED, "created",
                        conversation_id=conversation_id)
            return {"attachment_id": attachment_id, "name": name, "size": len(content),
                    "sha256": sha256, "created_at": created_at}

    def list_attachments(self, ctx: MemoryActorContext, conversation_id: str) -> dict[str, Any]:
        self._check_enabled()
        with self._read_txn() as conn:
            conv = self._attachment_scope(conn, ctx, conversation_id)
            rows = conn.execute(
                f"SELECT {_ATTACHMENT_FIELDS} FROM conversation_attachments "
                "WHERE conversation_id=? ORDER BY created_at, attachment_id",
                (conversation_id,),
            )
            writable = conv.status is ConversationStatus.ACTIVE
            if writable and conv.project_id:
                project = conn.execute("SELECT status FROM projects WHERE project_id=?",
                                       (conv.project_id,)).fetchone()
                writable = project is not None and project["status"] == ProjectStatus.ACTIVE.value
            return {"items": [dict(row) for row in rows], "writable": writable}

    def get_attachment(
        self, ctx: MemoryActorContext, conversation_id: str, attachment_id: str,
    ) -> tuple[str, bytes]:
        self._check_enabled()
        with self._read_txn() as conn:
            self._attachment_scope(conn, ctx, conversation_id)
            row = conn.execute(
                "SELECT name, content, sha256 FROM conversation_attachments "
                "WHERE conversation_id=? AND attachment_id=?", (conversation_id, attachment_id),
            ).fetchone()
            if row is None:
                raise MemoryNotFoundError("attachment unavailable")
            if hashlib.sha256(row["content"]).hexdigest() != row["sha256"]:
                raise MemoryCorruptionError("attachment integrity check failed")
            return row["name"], row["content"]

    def delete_attachment(
        self, ctx: MemoryActorContext, conversation_id: str, attachment_id: str,
    ) -> None:
        self._check_enabled()
        with self._txn() as conn:
            self._attachment_scope(conn, ctx, conversation_id)
            deleted = conn.execute(
                "DELETE FROM conversation_attachments WHERE conversation_id=? AND attachment_id=?",
                (conversation_id, attachment_id),
            )
            if not deleted.rowcount:
                raise MemoryNotFoundError("attachment unavailable")
            self._audit(conn, ctx, "attachment_delete", MemoryAuditOutcome.ALLOWED, "deleted",
                        conversation_id=conversation_id)

    # ---- messages -------------------------------------------------------------

    def _append(
        self,
        conn: sqlite3.Connection,
        ctx: MemoryActorContext,
        conv: ConversationRecord,
        inp: ConversationMessageInput,
        *,
        role: MessageRole,
        run_id: str | None,
        status: MessageStatus,
        idempotency_key: str | None,
        op: ConversationOperation,
    ) -> tuple[TrustedConversationMessage, bool]:
        """Atomic append: idempotency replay, atomic seq allocation, quota
        enforcement, digest — all in the caller's BEGIN IMMEDIATE txn.
        Returns (message, created): created=False means an idempotency replay
        returned the ORIGINAL message."""
        if _contains_secret(inp.content):
            self._audit(conn, ctx, op.value, MemoryAuditOutcome.VALIDATION_FAILED,
                        "credential_refused", conversation_id=conv.conversation_id)
            raise MemoryValidationError("credential-shaped content is refused")
        if not self._refs_accessible(conn, ctx, inp.source_refs):
            self._audit(conn, ctx, op.value, MemoryAuditOutcome.DENIED,
                        "policy_denied", conversation_id=conv.conversation_id,
                        detail="source reference not accessible")
            raise MemoryDeniedError(
                "policy_denied", "a referenced source is not accessible to you")
        if idempotency_key is not None:
            if not IDEMPOTENCY_KEY_PATTERN.match(idempotency_key or ""):
                raise MemoryValidationError("invalid idempotency_key")
            # M5-A3: namespaced composite key "<ns>:<key>:<request-digest>".
            # - same authorized op + same key + same canonical request digest ->
            #   this lookup (and the UNIQUE constraint) collapse the duplicate
            #   onto the ORIGINAL message;
            # - same key with different content/role/author/refs/op -> different
            #   digest -> EXPLICIT conflict, never silently collapsed;
            # - "u:" (user) and "r:" (runtime) namespaces never collide;
            # - the lookup happens only AFTER conversation authorization, and
            #   the digest binds the author, so another principal cannot
            #   discover or replay someone else's submission.
            ns = "u" if op is ConversationOperation.APPEND_USER else "r"
            req = {
                "op": op.value, "ns": ns, "role": role.value,
                "author": ctx.principal.id, "content": inp.content,
                "source_refs": list(inp.source_refs),
                "artifact_refs": list(inp.artifact_refs),
                "run_id": run_id, "status": status.value,
            }
            digest = hashlib.sha256(canonical_json(req).encode("utf-8")).hexdigest()
            composite = f"{ns}:{idempotency_key}:{digest}"
            pat = f"{ns}:{_escape_like(idempotency_key)}:%"
            row = conn.execute(
                "SELECT * FROM conversation_messages WHERE conversation_id=? "
                "AND idempotency_key LIKE ? ESCAPE '\\'",
                (conv.conversation_id, pat),
            ).fetchone()
            if row is not None:
                if row["idempotency_key"] == composite:
                    # duplicate submission collapses onto the ORIGINAL message
                    self._audit(conn, ctx, op.value, MemoryAuditOutcome.ALLOWED, "ok",
                                conversation_id=conv.conversation_id,
                                integrity_sha256=row["integrity_sha256"],
                                detail="idempotent replay")
                    return self._msg_from_row(row), False
                self._audit(conn, ctx, op.value, MemoryAuditOutcome.DENIED,
                            "revision_conflict", conversation_id=conv.conversation_id,
                            detail="idempotency key reused with a different request")
                raise MemoryConflictError(
                    "idempotency key already used with a different request digest")
            stored_key: str | None = composite
        else:
            stored_key = None
        settings = self._settings_of(conv)
        msg_count = self._meta_int(conn, f"msg_count:{conv.conversation_id}")
        max_msgs = min(settings.max_messages,
                       self._limits.max_messages_per_conversation)
        if msg_count + 1 > max_msgs:
            self._audit(conn, ctx, op.value, MemoryAuditOutcome.DENIED,
                        "quota_exceeded", conversation_id=conv.conversation_id)
            raise MemoryQuotaError("message quota exceeded for conversation")
        content_bytes = len(inp.content.encode("utf-8"))
        hist_bytes = self._meta_int(conn, f"hist_bytes:{conv.conversation_id}")
        max_hist = min(settings.max_history_bytes, self._limits.max_history_bytes)
        if hist_bytes + content_bytes > max_hist:
            self._audit(conn, ctx, op.value, MemoryAuditOutcome.DENIED,
                        "quota_exceeded", conversation_id=conv.conversation_id,
                        detail="history bytes")
            raise MemoryQuotaError("history byte limit exceeded for conversation")
        # atomic seq allocation: MAX(seq)+1 inside BEGIN IMMEDIATE, with
        # UNIQUE(conversation_id, seq) as the hard backstop
        seq = conn.execute(
            "SELECT COALESCE(MAX(seq), 0) + 1 FROM conversation_messages "
            "WHERE conversation_id=?", (conv.conversation_id,),
        ).fetchone()[0]
        try:
            msg = mint_message(conversation=conv, author=ctx.principal, role=role,
                               inp=inp, seq=seq, now=self._now(), run_id=run_id,
                               status=status)
        except ValueError as e:
            self._audit(conn, ctx, op.value, MemoryAuditOutcome.DENIED,
                        "mint_refused", conversation_id=conv.conversation_id,
                        detail=str(e)[:512])
            raise MemoryDeniedError("mint_refused", str(e)) from e
        conn.execute(
            "INSERT INTO conversation_messages (message_id, conversation_id, seq, "
            "role, author, content, run_id, source_refs_json, artifact_refs_json, "
            "status, idempotency_key, created_at, integrity_sha256) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (msg.message_id, msg.conversation_id, msg.seq, msg.role.value,
             msg.author, msg.content, msg.run_id,
             canonical_json(list(msg.source_refs)),
             canonical_json(list(msg.artifact_refs)),
             msg.status.value, stored_key, msg.created_at,
             msg.integrity_sha256),
        )
        self._bump(conn, f"msg_count:{conv.conversation_id}", 1)
        self._bump(conn, f"hist_bytes:{conv.conversation_id}", content_bytes)
        self._audit(conn, ctx, op.value, MemoryAuditOutcome.ALLOWED, "created",
                    conversation_id=conv.conversation_id,
                    integrity_sha256=msg.integrity_sha256)
        return msg, True

    def _load_active_conv_for_write(self, conn: sqlite3.Connection,
                                    ctx: MemoryActorContext,
                                    conversation_id: str,
                                    op: ConversationOperation) -> ConversationRecord:
        conv = self._load_conversation(conn, conversation_id)
        self._authorize(conn, ctx, op, conv=conv)
        if conv.status is not ConversationStatus.ACTIVE:
            self._audit(conn, ctx, op.value, MemoryAuditOutcome.DENIED,
                        "not_active", conversation_id=conversation_id)
            raise MemoryValidationError(
                "archived conversations accept no new messages")
        if conv.project_id is not None:
            self._require_active_project(conn, conv.project_id)
        return conv

    def append_user_message(
        self,
        ctx: MemoryActorContext,
        conversation_id: str,
        inp: ConversationMessageInput,
        *,
        idempotency_key: str | None = None,
    ) -> TrustedConversationMessage:
        """UNTRUSTED entry point: always a USER message authored by the ctx
        principal (must be user/client kind — mint refuses anything else).
        Owner or project owner/member; viewers are read-only."""
        return self.append_user_message_ex(
            ctx, conversation_id, inp, idempotency_key=idempotency_key,
        )[0]

    def append_user_message_ex(
        self,
        ctx: MemoryActorContext,
        conversation_id: str,
        inp: ConversationMessageInput,
        *,
        idempotency_key: str | None = None,
        supervisor_ctx: MemoryActorContext | None = None,
        lease_generation: int | None = None,
    ) -> tuple[TrustedConversationMessage, bool]:
        """Like append_user_message but also returns whether THIS call created
        the message (False = idempotent replay of the original). The trusted
        turn runner also supplies its supervisor context and lease generation
        so the user write cannot race a takeover or a project revocation.
        """
        self._check_enabled()
        if not isinstance(ctx, MemoryActorContext):
            raise MemoryDeniedError("untrusted_context",
                                    "ctx must be a MemoryActorContext")
        with self._txn() as conn:
            conv = self._load_active_conv_for_write(
                conn, ctx, conversation_id, ConversationOperation.APPEND_USER)
            if supervisor_ctx is not None or lease_generation is not None:
                if (not isinstance(supervisor_ctx, MemoryActorContext)
                        or supervisor_ctx.principal.kind != "supervisor"
                        or supervisor_ctx.run_id is None or lease_generation is None
                        or supervisor_ctx.initiator != ctx.principal.id
                        or conv.owner != ctx.principal.id
                        or supervisor_ctx.project_id != conv.project_id
                        or (conv.project_id is not None
                            and self._role_of(conn, ctx.principal.id, conv.project_id) is None)):
                    raise MemoryDeniedError("policy_denied", "invalid turn write binding")
                self._authorize_runtime_append(
                    conn, supervisor_ctx, conv, supervisor_ctx.run_id, lease_generation,
                )
            return self._append(conn, ctx, conv, inp, role=MessageRole.USER,
                                run_id=None, status=MessageStatus.COMPLETE,
                                idempotency_key=idempotency_key,
                                op=ConversationOperation.APPEND_USER)

    def append_runtime_message(
        self,
        ctx: MemoryActorContext,
        conversation_id: str,
        inp: ConversationMessageInput,
        *,
        role: MessageRole,
        run_id: str | None = None,
        status: MessageStatus = MessageStatus.COMPLETE,
        idempotency_key: str | None = None,
        lease_generation: int | None = None,
    ) -> TrustedConversationMessage:
        """TRUSTED entry point for assistant/system/tool messages. The role
        must be a runtime role and the author an agent/supervisor/operator —
        untrusted clients cannot reach this path with a forged role. Bound to
        the initiating user principal (M4B-A2). INCOMPLETE/FAILED statuses
        persist interrupted/failed responses honestly; never replayed."""
        self._check_enabled()
        if not isinstance(ctx, MemoryActorContext):
            raise MemoryDeniedError("untrusted_context",
                                    "ctx must be a MemoryActorContext")
        if not isinstance(role, MessageRole) or role not in RUNTIME_ROLES:
            raise MemoryValidationError("role must be a runtime role")
        with self._txn() as conn:
            conv = self._load_conversation(conn, conversation_id)
            if conv.status is not ConversationStatus.ACTIVE:
                self._audit(conn, ctx, ConversationOperation.APPEND_RUNTIME.value,
                            MemoryAuditOutcome.DENIED, "not_active",
                            conversation_id=conversation_id)
                raise MemoryValidationError(
                    "archived conversations accept no new messages")
            if conv.project_id is not None:
                self._require_active_project(conn, conv.project_id)
            self._authorize_runtime_append(conn, ctx, conv, run_id, lease_generation)
            return self._append(conn, ctx, conv, inp, role=role, run_id=run_id,
                                status=status, idempotency_key=idempotency_key,
                                op=ConversationOperation.APPEND_RUNTIME)[0]

    def history(self, ctx: MemoryActorContext, conversation_id: str,
                query: HistoryQuery) -> ConversationHistory:
        """Bounded paginated history: stable seq order, bounded page size AND
        page bytes, explicit truncation at message boundaries. No unrestricted
        dumps; the whole conversation is never loaded into RAM. Digest-verified;
        corruption fails closed."""
        self._check_enabled()
        if not isinstance(query, HistoryQuery):
            query = HistoryQuery.model_validate(query)
        try:
            with self._read_txn() as conn:
                return self._history_inner(conn, ctx, conversation_id, query)
        except MemoryCorruptionError:
            # audit the fail-closed corruption in a SEPARATE txn
            with self._txn() as conn:
                self._audit(conn, ctx, ConversationOperation.HISTORY.value,
                            MemoryAuditOutcome.DENIED, "corruption_fail_closed",
                            conversation_id=conversation_id)
            raise

    def _history_inner(self, conn: sqlite3.Connection, ctx: MemoryActorContext,
                       conversation_id: str,
                       query: HistoryQuery) -> ConversationHistory:
        conv = self._load_conversation(conn, conversation_id)
        d = self._policy.allows(
            ctx.role, ctx.principal, ConversationOperation.HISTORY, conv=conv,
            project_role_fn=self._oracle(conn),
        )
        if not d.allow:
            self._audit(conn, ctx, ConversationOperation.HISTORY.value,
                        MemoryAuditOutcome.DENIED, "policy_denied",
                        conversation_id=conversation_id, detail=d.reason[:512])
            raise MemoryDeniedError("policy_denied", d.reason)
        # fetch limit+1 to compute has_more without a COUNT leak pattern
        rows = conn.execute(
            "SELECT * FROM conversation_messages WHERE conversation_id=? "
            "AND seq > ? ORDER BY seq ASC LIMIT ?",
            (conversation_id, query.after_seq, query.limit + 1),
        ).fetchall()
        has_more = len(rows) > query.limit
        rows = rows[: query.limit]
        page_cap = self._limits.max_history_page_bytes
        messages: list[TrustedConversationMessage] = []
        page_bytes = 0
        truncated = False
        for row in rows:
            msg = self._msg_from_row(row)  # digest-verified, raises on corrupt
            b = len(msg.content.encode("utf-8"))
            if page_bytes + b > page_cap and messages:
                truncated = True
                has_more = True
                break
            messages.append(msg)
            page_bytes += b
        next_after = messages[-1].seq if messages else query.after_seq
        self._audit(conn, ctx, ConversationOperation.HISTORY.value,
                    MemoryAuditOutcome.ALLOWED, "ok",
                    conversation_id=conversation_id)
        return ConversationHistory(
            messages=tuple(messages), has_more=has_more,
            next_after_seq=next_after, page_bytes=page_bytes,
            truncated=truncated,
        )

    # ---- counters -------------------------------------------------------------

    def verify_counters(self) -> dict[str, Any]:
        """Compare meta counters against actual table contents (drift report)."""
        with self._read_txn() as conn:
            drift: dict[str, Any] = {}
            for row in conn.execute(
                    "SELECT owner, COUNT(*) n FROM conversations WHERE project_id IS NULL "
                    "GROUP BY owner").fetchall():
                stored = self._meta_int(conn, f"conv_count:{row['owner']}")
                if stored != row["n"]:
                    drift[f"conv_count:{row['owner']}"] = (stored, row["n"])
            for row in conn.execute(
                    "SELECT project_id, COUNT(*) n FROM conversations "
                    "WHERE project_id IS NOT NULL GROUP BY project_id").fetchall():
                stored = self._meta_int(conn, f"conv_count:proj:{row['project_id']}")
                if stored != row["n"]:
                    drift[f"conv_count:proj:{row['project_id']}"] = (stored, row["n"])
            for row in conn.execute(
                    "SELECT conversation_id, COUNT(*) n, "
                    "SUM(length(CAST(content AS BLOB))) b FROM conversation_messages "
                    "GROUP BY conversation_id").fetchall():
                cid = row["conversation_id"]
                if self._meta_int(conn, f"msg_count:{cid}") != row["n"]:
                    drift[f"msg_count:{cid}"] = (
                        self._meta_int(conn, f"msg_count:{cid}"), row["n"])
                if self._meta_int(conn, f"hist_bytes:{cid}") != (row["b"] or 0):
                    drift[f"hist_bytes:{cid}"] = (
                        self._meta_int(conn, f"hist_bytes:{cid}"), row["b"] or 0)
            return {"ok": not drift, "drift": drift}

    def repair_counters(self, ctx: MemoryActorContext) -> dict[str, Any]:
        """Operator-only counter repair after detected drift."""
        self._check_enabled()
        if ctx.role.value != "operator":
            raise MemoryDeniedError("policy_denied", "operator only")
        with self._txn() as conn:
            def _set(key: str, val: int) -> None:
                conn.execute(
                    "INSERT INTO meta (key, value) VALUES (?, ?) "
                    "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                    (key, str(val)))
            for row in conn.execute(
                    "SELECT owner, COUNT(*) n FROM conversations WHERE project_id IS NULL "
                    "GROUP BY owner").fetchall():
                _set(f"conv_count:{row['owner']}", row["n"])
            for row in conn.execute(
                    "SELECT project_id, COUNT(*) n FROM conversations "
                    "WHERE project_id IS NOT NULL GROUP BY project_id").fetchall():
                _set(f"conv_count:proj:{row['project_id']}", row["n"])
            for row in conn.execute(
                    "SELECT conversation_id, COUNT(*) n, "
                    "SUM(length(CAST(content AS BLOB))) b FROM conversation_messages "
                    "GROUP BY conversation_id").fetchall():
                _set(f"msg_count:{row['conversation_id']}", row["n"])
                _set(f"hist_bytes:{row['conversation_id']}", row["b"] or 0)
            self._audit(conn, ctx, "repair_counters",
                        MemoryAuditOutcome.ALLOWED, "updated")
        return self.verify_counters()

    def stats(self) -> dict[str, Any]:
        with self._read_txn() as conn:
            return {
                "conversations": conn.execute(
                    "SELECT COUNT(*) FROM conversations").fetchone()[0],
                "messages": conn.execute(
                    "SELECT COUNT(*) FROM conversation_messages").fetchone()[0],
                "audit_rows": conn.execute(
                    "SELECT COUNT(*) FROM conversation_audit").fetchone()[0],
            }
