"""M4B persistent PROJECT repository (schema v15).

Thin repository over the existing CheckpointStore SQLite infrastructure — no
parallel database engine. Ownership uses the STABLE principal id (token
rotation never orphans projects; the temporary run lease owner is never data
ownership). Membership is deny-by-default, read from project_members inside the
same transaction (revalidated at the txn boundary). Project identifiers are
identifiers, never credentials. Destructive project deletion is NOT implemented
in M4B (deferred to M7); archive is the only terminal state. All mutations are
atomic, optimistic-revision checked and digest-verified on load. Disabled by
default; when disabled nothing is written.
"""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Any

from ..checkpoints import SCHEMA_VERSION, CheckpointStore
from .audit import MemoryAuditOutcome
from .context import MemoryActorContext
from .contracts import PRINCIPAL_ID_PATTERN, MemoryContractError, _check_text
from .projects import (
    ProjectLimits,
    ProjectMembership,
    ProjectOperation,
    ProjectPolicy,
    ProjectRecord,
    ProjectRecordInput,
    ProjectRole,
    ProjectSettings,
    ProjectStatus,
    mint_project,
    project_from_fields,
)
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
)

#: bounded audit retention per table (metadata only, keep newest)
MAX_AUDIT_ROWS = 100_000
#: bounded list page
MAX_LIST_PAGE = 500

_PROJECT_COLS = ("project_id", "owner", "status", "title", "description",
                 "settings_json", "revision", "created_at", "updated_at",
                 "integrity_sha256")


class ProjectStore:
    """Durable project repository (schema v15). Disabled by default."""

    def __init__(
        self,
        path: str | None = None,
        *,
        store: CheckpointStore | None = None,
        enabled: bool = False,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
        limits: ProjectLimits | None = None,
    ) -> None:
        self._clock = clock
        self._limits = limits or ProjectLimits()
        self._policy = ProjectPolicy()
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
        if not self._table_exists("projects"):
            raise MemoryError("project tables missing — open with CheckpointStore first")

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
                "project store is disabled by default; enable it explicitly"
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
        project_id: str | None = None,
        integrity_sha256: str | None = None,
        detail: str = "",
    ) -> None:
        """Bounded structured audit row in the SAME transaction. Actor is the
        trusted ctx principal; detail is bounded and never raw content."""
        actor = ctx.principal.id if ctx is not None else "system:project_store"
        conn.execute(
            "INSERT INTO project_audit (project_id, op, actor, outcome, reason_code, "
            "detail, integrity_sha256, at) VALUES (?,?,?,?,?,?,?,?)",
            (project_id, op, actor, outcome.value, reason_code,
             detail[:512], integrity_sha256, self._now_iso()),
        )
        conn.execute(
            "DELETE FROM project_audit WHERE seq <= "
            "(SELECT seq FROM project_audit ORDER BY seq DESC LIMIT 1 OFFSET ?)",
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
        """Trusted membership oracle bound to THIS transaction (revalidated at
        the txn boundary — never a caller-supplied flag)."""
        return lambda p, proj: self._role_of(conn, p, proj)

    def membership_oracle(self):
        """Trusted oracle for injecting into MemoryActorContext (e.g. so
        MemoryStore retrieval can authorize project-scoped memory)."""
        self._check_enabled()

        def fn(principal_id: str, project_id: str) -> ProjectRole | None:
            with self._lock:
                return self._role_of(self._conn, principal_id, project_id)

        return fn

    def _authorize(
        self,
        conn: sqlite3.Connection,
        ctx: MemoryActorContext,
        op: ProjectOperation,
        *,
        project: ProjectRecord | None = None,
    ) -> None:
        """Deny -> audit DENIED + raise MemoryDeniedError. Role/ownership/
        membership all derive from ctx + the in-txn oracle."""
        if not isinstance(ctx, MemoryActorContext):
            raise MemoryDeniedError("untrusted_context",
                                    "ctx must be a MemoryActorContext")
        d = self._policy.allows(
            ctx.role, ctx.principal, op, project=project,
            project_role_fn=self._oracle(conn),
        )
        if not d.allow:
            self._audit(conn, ctx, op.value, MemoryAuditOutcome.DENIED,
                        "policy_denied",
                        project_id=project.project_id if project else None,
                        detail=d.reason[:512])
            raise MemoryDeniedError("policy_denied", d.reason)

    # ---- row mapping ----------------------------------------------------------

    def _load_project(self, conn: sqlite3.Connection, project_id: str) -> ProjectRecord:
        row = conn.execute(
            "SELECT * FROM projects WHERE project_id=?", (project_id,)
        ).fetchone()
        if row is None:
            raise MemoryNotFoundError(f"project {project_id!r} not found")
        fields = {c: row[c] for c in _PROJECT_COLS}
        try:
            return project_from_fields(fields)
        except MemoryContractError as e:
            raise MemoryCorruptionError(str(e)) from e

    @staticmethod
    def _row_to_membership(row: sqlite3.Row) -> ProjectMembership:
        return ProjectMembership(
            principal_id=row["principal_id"], project_id=row["project_id"],
            role=ProjectRole(row["role"]), granted_by=row["granted_by"],
            granted_at=row["granted_at"],
        )

    # ---- public operations ----------------------------------------------------

    def create(self, ctx: MemoryActorContext, inp: ProjectRecordInput) -> ProjectRecord:
        self._check_enabled()
        if not isinstance(ctx, MemoryActorContext):
            raise MemoryDeniedError("untrusted_context",
                                    "ctx must be a MemoryActorContext")
        if _contains_secret(inp.title) or _contains_secret(inp.description):
            with self._txn() as conn:
                self._audit(conn, ctx, ProjectOperation.CREATE.value,
                            MemoryAuditOutcome.VALIDATION_FAILED, "credential_refused")
            raise MemoryValidationError("credential-shaped content is refused")
        with self._txn() as conn:
            self._authorize(conn, ctx, ProjectOperation.CREATE)
            owner = ctx.principal.id
            count = self._meta_int(conn, f"proj_count:{owner}")
            if count + 1 > self._limits.max_projects_per_principal:
                self._audit(conn, ctx, ProjectOperation.CREATE.value,
                            MemoryAuditOutcome.DENIED, "quota_exceeded",
                            detail="max_projects_per_principal")
                raise MemoryQuotaError("project quota exceeded for principal")
            rec = mint_project(actor=ctx.principal, inp=inp, now=self._now())
            conn.execute(
                "INSERT INTO projects (project_id, owner, status, title, description, "
                "settings_json, revision, created_at, updated_at, integrity_sha256) "
                "VALUES (?,?,?,?,?,?,?,?,?,?)",
                (rec.project_id, rec.owner, rec.status.value, rec.title,
                 rec.description, rec.settings_json, rec.revision, rec.created_at,
                 rec.updated_at, rec.integrity_sha256),
            )
            # owner membership is unique and consistent with project ownership
            conn.execute(
                "INSERT INTO project_members (project_id, principal_id, role, "
                "granted_by, granted_at) VALUES (?,?,?,?,?)",
                (rec.project_id, owner, ProjectRole.OWNER.value, owner,
                 self._now_iso()),
            )
            self._bump(conn, f"proj_count:{owner}", 1)
            self._bump(conn, f"member_count:{rec.project_id}", 1)
            self._audit(conn, ctx, ProjectOperation.CREATE.value,
                        MemoryAuditOutcome.ALLOWED, "created",
                        project_id=rec.project_id,
                        integrity_sha256=rec.integrity_sha256)
            return rec

    def get(self, ctx: MemoryActorContext, project_id: str) -> ProjectRecord | None:
        """Authorized get. Returns None for missing OR unauthorized projects
        (existence of other users' projects is not leaked). Digest-verified."""
        self._check_enabled()
        with self._txn() as conn:
            try:
                rec = self._load_project(conn, project_id)
            except MemoryNotFoundError:
                return None
            d = self._policy.allows(
                ctx.role, ctx.principal, ProjectOperation.READ, project=rec,
                project_role_fn=self._oracle(conn),
            )
            if not d.allow:
                self._audit(conn, ctx, ProjectOperation.READ.value,
                            MemoryAuditOutcome.DENIED, "policy_denied",
                            project_id=project_id, detail=d.reason[:512])
                return None
            return rec

    def list(
        self,
        ctx: MemoryActorContext,
        *,
        include_archived: bool = False,
        limit: int = 100,
        offset: int = 0,
    ) -> list[ProjectRecord]:
        """Bounded list. Non-operators see only their own or member projects —
        the SQL ownership/membership filter IS the object-level authorization."""
        self._check_enabled()
        if not isinstance(ctx, MemoryActorContext):
            raise MemoryDeniedError("untrusted_context",
                                    "ctx must be a MemoryActorContext")
        limit = max(1, min(int(limit), MAX_LIST_PAGE))
        offset = max(0, int(offset))
        with self._read_txn() as conn:
            if ctx.role.value == "operator":
                where = "1=1"
                params: list[Any] = []
            else:
                where = ("owner=? OR project_id IN "
                         "(SELECT project_id FROM project_members WHERE principal_id=?)")
                params = [ctx.principal.id, ctx.principal.id]
            if not include_archived:
                where = f"({where}) AND status='active'"
            rows = conn.execute(
                f"SELECT * FROM projects WHERE {where} "
                "ORDER BY created_at DESC, project_id ASC LIMIT ? OFFSET ?",
                (*params, limit, offset),
            ).fetchall()
            out: list[ProjectRecord] = []
            for row in rows:
                fields = {c: row[c] for c in _PROJECT_COLS}
                try:
                    out.append(project_from_fields(fields))
                except MemoryContractError:
                    self._audit(conn, ctx, ProjectOperation.LIST.value,
                                MemoryAuditOutcome.DENIED, "corruption_fail_closed",
                                project_id=row["project_id"])
                    continue  # corrupt rows are never returned
            self._audit(conn, ctx, ProjectOperation.LIST.value,
                        MemoryAuditOutcome.ALLOWED, "ok")
            return out

    def update(
        self,
        ctx: MemoryActorContext,
        project_id: str,
        *,
        title: str | None = None,
        description: str | None = None,
        settings: ProjectSettings | None = None,
        expected_revision: int,
    ) -> ProjectRecord:
        """Optimistic-revision update. Owner/operator only; viewers/members
        cannot modify. Archived projects reject updates."""
        self._check_enabled()
        if title is not None:
            title = _check_text(title, max_bytes=self._limits.max_title_bytes,
                                what="title")
        if description is not None:
            description = _check_text(description,
                                      max_bytes=self._limits.max_description_bytes,
                                      what="description")
        if settings is not None and not isinstance(settings, ProjectSettings):
            settings = ProjectSettings.model_validate(settings)
        if _contains_secret(title or "") or _contains_secret(description or ""):
            raise MemoryValidationError("credential-shaped content is refused")
        with self._txn() as conn:
            rec = self._load_project(conn, project_id)
            self._authorize(conn, ctx, ProjectOperation.UPDATE, project=rec)
            if rec.status is not ProjectStatus.ACTIVE:
                self._audit(conn, ctx, ProjectOperation.UPDATE.value,
                            MemoryAuditOutcome.DENIED, "not_active",
                            project_id=project_id)
                raise MemoryValidationError("archived projects cannot be modified")
            new_title = rec.title if title is None else title
            new_desc = rec.description if description is None else description
            new_settings = rec.settings_json if settings is None else _canonical_settings(settings)
            fields = {
                "project_id": rec.project_id, "owner": rec.owner,
                "status": rec.status.value, "title": new_title,
                "description": new_desc, "settings_json": new_settings,
                "revision": rec.revision + 1, "created_at": rec.created_at,
                "updated_at": self._now_iso(),
            }
            new_rec = project_from_fields(
                {**fields, "integrity_sha256": _digest(fields)})
            cur = conn.execute(
                "UPDATE projects SET status=?, title=?, description=?, settings_json=?, "
                "revision=?, updated_at=?, integrity_sha256=? "
                "WHERE project_id=? AND revision=?",
                (new_rec.status.value, new_rec.title, new_rec.description,
                 new_rec.settings_json, new_rec.revision, new_rec.updated_at,
                 new_rec.integrity_sha256, project_id, expected_revision),
            )
            if cur.rowcount == 0:
                self._audit(conn, ctx, ProjectOperation.UPDATE.value,
                            MemoryAuditOutcome.DENIED, "revision_conflict",
                            project_id=project_id)
                raise MemoryConflictError(
                    "revision conflict: project changed concurrently")
            self._audit(conn, ctx, ProjectOperation.UPDATE.value,
                        MemoryAuditOutcome.ALLOWED, "updated", project_id=project_id,
                        integrity_sha256=new_rec.integrity_sha256)
            return new_rec

    def rename(self, ctx: MemoryActorContext, project_id: str, *,
               title: str, expected_revision: int) -> ProjectRecord:
        return self.update(ctx, project_id, title=title,
                           expected_revision=expected_revision)

    def archive(self, ctx: MemoryActorContext, project_id: str, *,
                expected_revision: int) -> ProjectRecord:
        """Active -> archived. One-way in M4B (destructive deletion deferred
        to M7). Owner/operator only; optimistic revision."""
        self._check_enabled()
        with self._txn() as conn:
            rec = self._load_project(conn, project_id)
            self._authorize(conn, ctx, ProjectOperation.ARCHIVE, project=rec)
            if rec.status is not ProjectStatus.ACTIVE:
                self._audit(conn, ctx, ProjectOperation.ARCHIVE.value,
                            MemoryAuditOutcome.DENIED, "invalid_transition",
                            project_id=project_id)
                raise MemoryValidationError("project is not active")
            fields = {k: getattr(rec, k) for k in _PROJECT_COLS
                      if k != "integrity_sha256"}
            fields["status"] = ProjectStatus.ARCHIVED.value
            fields["revision"] = rec.revision + 1
            fields["updated_at"] = self._now_iso()
            new_rec = project_from_fields(
                {**fields, "integrity_sha256": _digest(fields)})
            cur = conn.execute(
                "UPDATE projects SET status=?, revision=?, updated_at=?, "
                "integrity_sha256=? WHERE project_id=? AND revision=?",
                (new_rec.status.value, new_rec.revision, new_rec.updated_at,
                 new_rec.integrity_sha256, project_id, expected_revision),
            )
            if cur.rowcount == 0:
                self._audit(conn, ctx, ProjectOperation.ARCHIVE.value,
                            MemoryAuditOutcome.DENIED, "revision_conflict",
                            project_id=project_id)
                raise MemoryConflictError(
                    "revision conflict: project changed concurrently")
            self._audit(conn, ctx, ProjectOperation.ARCHIVE.value,
                        MemoryAuditOutcome.ALLOWED, "archived", project_id=project_id,
                        integrity_sha256=new_rec.integrity_sha256)
            return new_rec

    def delete(self, ctx: MemoryActorContext, project_id: str, *, expected_revision: int) -> None:
        """Remove an empty archived project, without cascading other principals' data."""
        self._check_enabled()
        with self._txn() as conn:
            rec = self._load_project(conn, project_id)
            operation = ProjectOperation.DELETE
            self._authorize(conn, ctx, operation, project=rec)
            if rec.revision != expected_revision or rec.status is not ProjectStatus.ARCHIVED:
                raise MemoryConflictError("archive the current project before deletion")
            remaining = conn.execute(
                "SELECT EXISTS(SELECT 1 FROM conversations WHERE project_id=?) "
                "OR EXISTS(SELECT 1 FROM memories WHERE project_id=?)",
                (project_id, project_id),
            ).fetchone()[0]
            if remaining:
                raise MemoryConflictError("dispose of project records before deleting the project")
            conn.execute("DELETE FROM projects WHERE project_id=?", (project_id,))
            self._bump(conn, f"proj_count:{rec.owner}", -1)
            conn.execute("DELETE FROM meta WHERE key IN (?,?,?)", (
                f"member_count:{project_id}", f"conv_count:proj:{project_id}",
                f"mem_bytes:project:{project_id}",
            ))
            self._audit(conn, ctx, operation.value, MemoryAuditOutcome.ALLOWED, "deleted",
                        project_id=project_id, integrity_sha256=rec.integrity_sha256)

    # ---- membership -----------------------------------------------------------

    def add_member(
        self,
        ctx: MemoryActorContext,
        project_id: str,
        *,
        principal_id: str,
        role: ProjectRole,
        expected_revision: int | None = None,
    ) -> ProjectMembership:
        """Deny-by-default membership grant. Owner/operator only. The 'owner'
        role can NEVER be granted here (no ownership transfer in M4B; members
        cannot elevate themselves). Archived projects reject changes."""
        self._check_enabled()
        if not isinstance(ctx, MemoryActorContext):
            raise MemoryDeniedError("untrusted_context",
                                    "ctx must be a MemoryActorContext")
        if not PRINCIPAL_ID_PATTERN.match(principal_id or ""):
            raise MemoryValidationError("invalid principal id")
        if not isinstance(role, ProjectRole):
            role = ProjectRole(role)
        if role is ProjectRole.OWNER:
            with self._txn() as conn:
                self._audit(conn, ctx, ProjectOperation.MANAGE_MEMBERS.value,
                            MemoryAuditOutcome.DENIED, "mint_refused",
                            project_id=project_id,
                            detail="owner role cannot be granted")
            raise MemoryDeniedError("mint_refused",
                                    "ownership transfer is not authorized in M4B")
        with self._txn() as conn:
            rec = self._load_project(conn, project_id)
            self._authorize(conn, ctx, ProjectOperation.MANAGE_MEMBERS, project=rec)
            if rec.status is not ProjectStatus.ACTIVE:
                self._audit(conn, ctx, ProjectOperation.MANAGE_MEMBERS.value,
                            MemoryAuditOutcome.DENIED, "not_active",
                            project_id=project_id)
                raise MemoryValidationError("archived projects cannot be modified")
            if expected_revision is not None and rec.revision != expected_revision:
                self._audit(conn, ctx, ProjectOperation.MANAGE_MEMBERS.value,
                            MemoryAuditOutcome.DENIED, "revision_conflict",
                            project_id=project_id)
                raise MemoryConflictError(
                    "revision conflict: project changed concurrently")
            count = self._meta_int(conn, f"member_count:{project_id}")
            if count + 1 > self._limits.max_members_per_project:
                self._audit(conn, ctx, ProjectOperation.MANAGE_MEMBERS.value,
                            MemoryAuditOutcome.DENIED, "quota_exceeded",
                            project_id=project_id,
                            detail="max_members_per_project")
                raise MemoryQuotaError("member quota exceeded for project")
            existing = self._role_of(conn, principal_id, project_id)
            if existing is not None:
                self._audit(conn, ctx, ProjectOperation.MANAGE_MEMBERS.value,
                            MemoryAuditOutcome.DENIED, "revision_conflict",
                            project_id=project_id, detail="already a member")
                raise MemoryConflictError("principal is already a member")
            granted_at = self._now_iso()
            conn.execute(
                "INSERT INTO project_members (project_id, principal_id, role, "
                "granted_by, granted_at) VALUES (?,?,?,?,?)",
                (project_id, principal_id, role.value, ctx.principal.id, granted_at),
            )
            self._bump(conn, f"member_count:{project_id}", 1)
            self._audit(conn, ctx, ProjectOperation.MANAGE_MEMBERS.value,
                        MemoryAuditOutcome.ALLOWED, "created", project_id=project_id,
                        detail=f"role={role.value}")
            return ProjectMembership(
                principal_id=principal_id, project_id=project_id, role=role,
                granted_by=ctx.principal.id, granted_at=granted_at)

    def remove_member(self, ctx: MemoryActorContext, project_id: str, *,
                      principal_id: str) -> None:
        """Remove a member. The owner membership row can never be removed."""
        self._check_enabled()
        with self._txn() as conn:
            rec = self._load_project(conn, project_id)
            self._authorize(conn, ctx, ProjectOperation.MANAGE_MEMBERS, project=rec)
            if rec.status is not ProjectStatus.ACTIVE:
                self._audit(conn, ctx, ProjectOperation.MANAGE_MEMBERS.value,
                            MemoryAuditOutcome.DENIED, "not_active",
                            project_id=project_id)
                raise MemoryValidationError("archived projects cannot be modified")
            if self._role_of(conn, principal_id, project_id) is ProjectRole.OWNER:
                self._audit(conn, ctx, ProjectOperation.MANAGE_MEMBERS.value,
                            MemoryAuditOutcome.DENIED, "mint_refused",
                            project_id=project_id, detail="cannot remove owner")
                raise MemoryDeniedError("mint_refused", "cannot remove the owner")
            cur = conn.execute(
                "DELETE FROM project_members WHERE project_id=? AND principal_id=?",
                (project_id, principal_id),
            )
            if cur.rowcount == 0:
                raise MemoryNotFoundError("membership not found")
            self._bump(conn, f"member_count:{project_id}", -1)
            self._audit(conn, ctx, ProjectOperation.MANAGE_MEMBERS.value,
                        MemoryAuditOutcome.ALLOWED, "deleted", project_id=project_id)

    def list_members(self, ctx: MemoryActorContext, project_id: str, *,
                     limit: int = 100) -> list[ProjectMembership]:
        """Bounded member listing; owner/member/viewer (READ) may list."""
        self._check_enabled()
        limit = max(1, min(int(limit), self._limits.max_members_per_project))
        with self._txn() as conn:
            rec = self._load_project(conn, project_id)
            d = self._policy.allows(
                ctx.role, ctx.principal, ProjectOperation.READ, project=rec,
                project_role_fn=self._oracle(conn),
            )
            if not d.allow:
                self._audit(conn, ctx, ProjectOperation.READ.value,
                            MemoryAuditOutcome.DENIED, "policy_denied",
                            project_id=project_id, detail=d.reason[:512])
                raise MemoryDeniedError("policy_denied", d.reason)
            rows = conn.execute(
                "SELECT * FROM project_members WHERE project_id=? "
                "ORDER BY granted_at ASC, principal_id ASC LIMIT ?",
                (project_id, limit),
            ).fetchall()
            self._audit(conn, ctx, ProjectOperation.LIST.value,
                        MemoryAuditOutcome.ALLOWED, "ok", project_id=project_id)
            return [self._row_to_membership(r) for r in rows]

    # ---- counters -------------------------------------------------------------

    def verify_counters(self) -> dict[str, Any]:
        """Compare meta counters against actual table contents (drift report)."""
        with self._read_txn() as conn:
            drift: dict[str, Any] = {}
            for row in conn.execute(
                    "SELECT owner, COUNT(*) n FROM projects GROUP BY owner").fetchall():
                actual = row["n"]
                stored = self._meta_int(conn, f"proj_count:{row['owner']}")
                if stored != actual:
                    drift[f"proj_count:{row['owner']}"] = (stored, actual)
            for row in conn.execute(
                    "SELECT project_id, COUNT(*) n FROM project_members "
                    "GROUP BY project_id").fetchall():
                actual = row["n"]
                stored = self._meta_int(conn, f"member_count:{row['project_id']}")
                if stored != actual:
                    drift[f"member_count:{row['project_id']}"] = (stored, actual)
            return {"ok": not drift, "drift": drift}

    def repair_counters(self, ctx: MemoryActorContext) -> dict[str, Any]:
        """Operator-only counter repair after detected drift."""
        self._check_enabled()
        if ctx.role.value != "operator":
            raise MemoryDeniedError("policy_denied", "operator only")
        with self._txn() as conn:
            for row in conn.execute(
                    "SELECT owner, COUNT(*) n FROM projects GROUP BY owner").fetchall():
                conn.execute(
                    "INSERT INTO meta (key, value) VALUES (?, ?) "
                    "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                    (f"proj_count:{row['owner']}", str(row["n"])))
            for row in conn.execute(
                    "SELECT project_id, COUNT(*) n FROM project_members "
                    "GROUP BY project_id").fetchall():
                conn.execute(
                    "INSERT INTO meta (key, value) VALUES (?, ?) "
                    "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                    (f"member_count:{row['project_id']}", str(row["n"])))
            self._audit(conn, ctx, "repair_counters",
                        MemoryAuditOutcome.ALLOWED, "updated")
        return self.verify_counters()

    def stats(self) -> dict[str, Any]:
        with self._read_txn() as conn:
            return {
                "projects": conn.execute(
                    "SELECT COUNT(*) FROM projects").fetchone()[0],
                "members": conn.execute(
                    "SELECT COUNT(*) FROM project_members").fetchone()[0],
                "audit_rows": conn.execute(
                    "SELECT COUNT(*) FROM project_audit").fetchone()[0],
            }


def _canonical_settings(settings: ProjectSettings) -> str:
    from .contracts import canonical_json
    return canonical_json(settings.model_dump(mode="json"))


def _digest(fields: dict[str, Any]) -> str:
    from .contracts import integrity_digest
    return integrity_digest(fields)
