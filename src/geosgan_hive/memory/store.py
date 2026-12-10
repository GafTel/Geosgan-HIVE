"""M2 durable memory repository on the existing SQLite infrastructure (v14).

Design rules:
- Thin layer over the SAME database CheckpointStore uses (schema v14 memory
  tables). No parallel engine. Construct via `MemoryStore(path)` (own
  connection — cross-process safe) or `MemoryStore(store=cp)` (shared).
- Every public operation is ONE atomic BEGIN IMMEDIATE transaction containing
  the record change + revision row + FTS index update + audit row.
- Authorization ALWAYS goes through MemoryPolicy with a trusted
  MemoryActorContext: role is derived from the principal, run scope from a
  trusted run_id, membership from an injected oracle, ownership from the
  principal. No caller-supplied role/ownership/scope flags exist here.
- Ownership is bound at mint time (owner = ctx.principal.id); agents/API
  clients can never supply it.
- Integrity: every load recomputes the canonical sha256 digest and FAILS
  CLOSED (MemoryCorruptionError) on mismatch; corrupted records are never
  returned.
- Expiration is evaluated against the store's TRUSTED clock only.
- Optimistic concurrency: exact expected_revision; one winner, explicit
  MemoryConflictError for losers; no partial writes, no silent lost updates,
  no automatic replay.
- FTS5 is optional: index maintained transactionally when available;
  otherwise bounded fallback (base-table listing only). Index content is
  NEVER trusted for authorization or lifecycle — those are enforced on the
  base table.
- Disabled by default (`enabled=False` refuses every operation and persists
  nothing).
- Sensitive persistence stays disabled (contract refuses it); working memory
  is never persisted (contract refuses it).
"""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from pydantic import ValidationError

from .. import checkpoints
from ..checkpoints import SCHEMA_VERSION, CheckpointStore
from ..tool_gateway import _SECRET_PATTERNS  # reuse the existing secret shapes
from .audit import MemoryAuditOutcome, build_audit_event
from .consent import SensitiveNoteRequest
from .consolidation import ConsolidationRequest, record_consolidation_edges
from .context import MemoryActorContext
from .contracts import (
    MAX_CONTENT_BYTES,
    MEMORY_ID_PATTERN,
    MemoryContractError,
    MemoryOrigin,
    MemoryRecordInput,
    MemoryType,
    Principal,
    RetentionPolicy,
    Sensitivity,
    Trust,
    TrustedMemoryRecord,
    _check_text,
    mint_trusted_record,
    trusted_record_from_fields,
)
from .lifecycle import (
    LifecycleState,
    check_expected_revision,
    is_retrievable,
    prepare_update,
    validate_transition,
)
from .policy import MemoryPermission, MemoryPolicy, Role
from .projects import ProjectSettings, ProjectStatus, project_from_fields
from .transfer import MAX_TRANSFER_BYTES, MAX_TRANSFER_RECORDS, MemoryTransfer, TransferRecord


class MemoryError(RuntimeError):
    """Base error for the memory store."""


class MemoryDisabledError(MemoryError):
    """The memory engine is disabled (default): nothing is read or written."""


class MemoryDeniedError(MemoryError):
    """Authorization denial (policy). Carries a structured reason_code."""

    def __init__(self, reason_code: str, message: str = ""):
        super().__init__(message or reason_code)
        self.reason_code = reason_code


class MemoryValidationError(MemoryError):
    """Contract validation failure (distinct from authorization denial)."""


class MemoryNotFoundError(MemoryError):
    pass


class MemoryConflictError(MemoryError):
    """Optimistic-concurrency conflict (expected_revision mismatch)."""


class MemoryCorruptionError(MemoryError):
    """Integrity digest mismatch — fail closed, never return the record."""


class MemoryQuotaError(MemoryError):
    """A configured storage limit would be exceeded. Explicit; NEVER silently
    evicts an active user memory to make room."""


@dataclass(frozen=True)
class MemoryLimits:
    """Bounded retention / storage limits, enforced atomically in the write
    transaction. Byte limits count UTF-8 content bytes."""

    max_content_bytes: int = MAX_CONTENT_BYTES
    max_records_global: int = 100_000
    max_records_per_owner: int = 10_000
    max_bytes_per_owner: int = 20 * 1024 * 1024
    max_bytes_per_project: int = 50 * 1024 * 1024
    max_revisions_per_memory: int = 100
    max_audit_rows: int = 100_000
    sweep_batch: int = 500
    max_list: int = 200


_RECORD_COLS = (
    "memory_id", "owner", "project_id", "memory_type", "state", "origin", "trust",
    "sensitivity", "retention", "content", "source_ref", "provenance_json",
    "created_at", "updated_at", "expires_at", "revision", "parent_id",
    "retrievable", "integrity_sha256",
)

_INSERT_SQL = (
    "INSERT INTO memories (" + ",".join(_RECORD_COLS) + ") VALUES ("
    + ",".join("?" for _ in _RECORD_COLS) + ")"
)


class MemoryStore:
    """Durable memory repository (schema v14). Disabled by default."""

    def __init__(
        self,
        path: str | None = None,
        *,
        store: CheckpointStore | None = None,
        enabled: bool = False,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
        limits: MemoryLimits | None = None,
        require_fts: bool | None = None,
        consolidation_enabled: bool = False,
        sensitive_enabled: bool = False,
        require_project_opt_in: bool = False,
    ) -> None:
        self._clock = clock
        self._limits = limits or MemoryLimits()
        self._policy = MemoryPolicy()
        # RLock: nested acquisitions inside one txn; shared with store= if given
        self._lock = threading.RLock()
        self.enabled = bool(enabled)
        self._consolidation_enabled = consolidation_enabled
        self._sensitive_enabled = sensitive_enabled
        self._require_project_opt_in = require_project_opt_in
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
            self._require_v14()
        # FTS5 mode: requested override wins; otherwise runtime capability AND
        # the index table must both be present (a DB indexed on another
        # machine, opened here without FTS5, runs in fallback mode)
        if require_fts is not None:
            self._fts = bool(require_fts) and self._fts_table_exists()
        else:
            # module-attribute call so tests can monkeypatch the capability
            self._fts = checkpoints._fts5_available() and self._fts_table_exists()

    # ---- infrastructure -----------------------------------------------------

    def _require_v14(self) -> None:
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
                "CheckpointStore first so the v14 migration runs"
            )
        if not self._table_exists("memories"):
            raise MemoryError("memory tables missing — open with CheckpointStore first")

    def _table_exists(self, name: str) -> bool:
        row = self._conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)
        ).fetchone()
        return row is not None

    def _fts_table_exists(self) -> bool:
        row = self._conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='memories_fts'"
        ).fetchone()
        return row is not None

    @property
    def fts_enabled(self) -> bool:
        return self._fts

    def _now(self) -> datetime:
        return self._clock()

    def _now_iso(self) -> str:
        return self._now().isoformat()

    def _check_enabled(self) -> None:
        if not self.enabled:
            raise MemoryDisabledError(
                "memory engine is disabled by default; enable it explicitly"
            )

    @contextmanager
    def _read_txn(self) -> Iterator[sqlite3.Connection]:
        """One consistent read snapshot (BEGIN DEFERRED) for retrieval; never
        takes the write lock, so concurrent writers are not blocked."""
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

    # ---- audit ---------------------------------------------------------------

    def _audit(
        self,
        conn: sqlite3.Connection,
        ctx: MemoryActorContext | None,
        op: MemoryPermission,
        outcome: MemoryAuditOutcome,
        reason_code: str,
        *,
        memory_id: str | None = None,
        integrity_sha256: str | None = None,
        detail: str = "",
    ) -> None:
        """Bounded structured audit row in the SAME transaction. Actor is the
        trusted context principal (never caller-forged); detail is bounded +
        redacted by the contract; free text is secondary to reason_code."""
        actor = ctx.principal.id if ctx is not None else "system:store"
        ev = build_audit_event(
            now=self._now(), op=op, actor=_system_actor(actor), outcome=outcome,
            scope="global", reason_code=reason_code, memory_id=memory_id,
            integrity_sha256=integrity_sha256, detail=detail,
        )
        conn.execute(
            "INSERT INTO memory_audit (memory_id, op, actor, outcome, scope, "
            "reason_code, detail, integrity_sha256, at) VALUES (?,?,?,?,?,?,?,?,?)",
            (ev.memory_id, ev.op.value, ev.actor, ev.outcome.value, ev.scope,
             ev.reason_code, ev.detail, ev.integrity_sha256, ev.occurred_at),
        )
        # bounded audit growth: keep the newest max_audit_rows (metadata only)
        conn.execute(
            "DELETE FROM memory_audit WHERE seq <= "
            "(SELECT seq FROM memory_audit ORDER BY seq DESC LIMIT 1 OFFSET ?)",
            (self._limits.max_audit_rows,),
        )

    # ---- row mapping ----------------------------------------------------------

    @staticmethod
    def _row_to_fields(row: sqlite3.Row) -> dict[str, Any]:
        fields = {c: row[c] for c in _RECORD_COLS}
        fields["retrievable"] = bool(fields["retrievable"])
        return fields

    def _load_record(self, conn: sqlite3.Connection, memory_id: str) -> TrustedMemoryRecord:
        """Load + digest-verify (fail closed on corruption)."""
        row = conn.execute(
            "SELECT * FROM memories WHERE memory_id=?", (memory_id,)
        ).fetchone()
        if row is None:
            raise MemoryNotFoundError(f"memory {memory_id!r} not found")
        try:
            return trusted_record_from_fields(self._row_to_fields(row))
        except MemoryContractError as e:
            raise MemoryCorruptionError(str(e)) from e

    @staticmethod
    def _record_values(rec: TrustedMemoryRecord) -> list[Any]:
        d = rec.model_dump(mode="json")
        return [d[c] for c in _RECORD_COLS]

    # ---- FTS maintenance (transactional; never trusted for authz) --------------

    def _fts_insert(self, conn: sqlite3.Connection, memory_id: str, content: str | None) -> None:
        if self._fts and content is not None:
            conn.execute(
                "INSERT INTO memories_fts (content, memory_id) VALUES (?, ?)",
                (content, memory_id),
            )

    def _fts_delete(self, conn: sqlite3.Connection, memory_id: str) -> None:
        if self._fts:
            conn.execute("DELETE FROM memories_fts WHERE memory_id=?", (memory_id,))

    def index_consistency(self) -> dict[str, int]:
        """Compare base-table indexed rows vs FTS rows, INCLUDING orphan index
        rows (FTS rows whose base record is not active/retrievable/content) —
        stale rows must be detectable in both directions (diagnostic only)."""
        with self._lock:
            base = self._conn.execute(
                "SELECT COUNT(*) FROM memories WHERE state='active' AND retrievable=1 "
                "AND content IS NOT NULL"
            ).fetchone()[0]
            if not self._fts:
                return {"base_indexed": base, "fts_indexed": -1, "orphans": -1,
                        "consistent": -1}
            fts = self._conn.execute("SELECT COUNT(*) FROM memories_fts").fetchone()[0]
            tok = self._conn.execute(
                "SELECT value FROM meta WHERE key='memory_fts_tokenizer'").fetchone()
            tokenizer_ok = (tok is not None and tok[0] == checkpoints._FTS_TOKENIZER)
            orphans = self._conn.execute(
                "SELECT COUNT(*) FROM memories_fts f WHERE NOT EXISTS ("
                "SELECT 1 FROM memories m WHERE m.memory_id=f.memory_id "
                "AND m.state='active' AND m.retrievable=1 AND m.content IS NOT NULL)"
            ).fetchone()[0]
            return {"base_indexed": base, "fts_indexed": fts, "orphans": orphans,
                    "tokenizer_ok": int(tokenizer_ok),
                    "consistent": int(base == fts and orphans == 0 and tokenizer_ok)}

    def rebuild_index(self, ctx: MemoryActorContext, *, batch: int = 1000) -> int:
        """Rebuild the FTS index from the base table. OPERATOR-ONLY (explicit
        authorization); one atomic transaction, so an interruption rolls back
        completely (no partial index); batches only bound the in-memory row
        fetch, not durability. Never runs in the background."""
        self._check_enabled()
        if not isinstance(ctx, MemoryActorContext) or ctx.role is not Role.OPERATOR:
            raise MemoryDeniedError("policy_denied", "index rebuild is operator-only")
        if not self._fts:
            raise MemoryError("FTS5 not enabled in this runtime/store")
        with self._txn() as conn:
            self._audit(conn, ctx, MemoryPermission.CONSOLIDATE,
                        MemoryAuditOutcome.ALLOWED, "rebuild_index")
            tok = conn.execute(
                "SELECT value FROM meta WHERE key='memory_fts_tokenizer'").fetchone()
            if tok is None or tok[0] != checkpoints._FTS_TOKENIZER:
                # M4-A2: an existing index built with a different tokenizer is
                # recreated with the pinned one, never trusted as-is
                conn.execute("DROP TABLE IF EXISTS memories_fts")
                checkpoints._exec_schema(conn, checkpoints._MEMORY_FTS_SCHEMA)
                conn.execute(
                    "INSERT INTO meta (key, value) VALUES ('memory_fts_tokenizer', ?) "
                    "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                    (checkpoints._FTS_TOKENIZER,))
            conn.execute("DELETE FROM memories_fts")
            total = 0
            rows = conn.execute(
                "SELECT memory_id, content FROM memories WHERE state='active' "
                "AND retrievable=1 AND content IS NOT NULL"
            ).fetchall()
            for i in range(0, len(rows), batch):
                self._fts_insert_many(conn, rows[i:i + batch])
                total += len(rows[i:i + batch])
        return total

    def _fts_insert_many(self, conn: sqlite3.Connection, rows: list) -> None:
        for r in rows:
            conn.execute(
                "INSERT INTO memories_fts (content, memory_id) VALUES (?, ?)",
                (r["content"], r["memory_id"]),
            )

    def ensure_index_consistent(self, ctx: MemoryActorContext) -> bool:
        """Repair the index before trusted retrieval: if FTS is enabled and
        drift is detected (missing or orphan rows), rebuild atomically.
        Returns True when the index was consistent (or FTS is off)."""
        c = self.index_consistency()
        if c["consistent"] in (1, -1):
            return True
        self.rebuild_index(ctx)
        return self.index_consistency()["consistent"] == 1

    # ---- quota (atomic, inside the write transaction) ---------------------------

    # M3-A4: quota counters live in the EXISTING meta table (no schema change)
    # and are updated in the SAME transaction as the write, so limit checks are
    # O(1) instead of scanning all of the owner's rows per insert (this was the
    # cause of the M2 10k-insert latency increase).
    @staticmethod
    def _meta_key(kind: str, scope: str) -> str:
        return f"mem_{kind}:{scope}"

    @staticmethod
    def _bump_meta(conn: sqlite3.Connection, key: str, delta: int) -> None:
        conn.execute(
            "INSERT INTO meta (key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value=CAST(value AS INTEGER)+?",
            (key, str(delta), str(delta)),
        )

    @staticmethod
    def _meta_int(conn: sqlite3.Connection, key: str) -> int:
        row = conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        try:
            return int(row["value"]) if row else 0
        except (TypeError, ValueError):
            return 0  # corrupted counter: fail safe toward the limit check below

    def _enforce_limits(self, conn: sqlite3.Connection, owner: str,
                        project_id: str | None, content_bytes: int) -> None:
        lim = self._limits
        g = self._meta_int(conn, self._meta_key("count", "global"))
        if g + 1 > lim.max_records_global:
            raise MemoryQuotaError("global record limit reached")
        oc = self._meta_int(conn, self._meta_key("count", owner))
        if oc + 1 > lim.max_records_per_owner:
            raise MemoryQuotaError("per-owner record limit reached")
        self._enforce_byte_limits(conn, owner, project_id, content_bytes)

    def _enforce_byte_limits(self, conn: sqlite3.Connection, owner: str,
                             project_id: str | None, content_bytes: int) -> None:
        if content_bytes <= 0:
            return
        lim = self._limits
        ob = self._meta_int(conn, self._meta_key("bytes", owner))
        if ob + content_bytes > lim.max_bytes_per_owner:
            raise MemoryQuotaError("per-owner byte limit reached")
        if project_id is not None and project_id != "global":
            pb = self._meta_int(conn, self._meta_key("bytes", f"project:{project_id}"))
            if pb + content_bytes > lim.max_bytes_per_project:
                raise MemoryQuotaError("per-project byte limit reached")

    def _apply_quota_delta(self, conn: sqlite3.Connection, *, owner: str,
                           project_id: str | None, content_bytes: int,
                           records: int) -> None:
        self._bump_meta(conn, self._meta_key("count", "global"), records)
        self._bump_meta(conn, self._meta_key("count", owner), records)
        self._bump_meta(conn, self._meta_key("bytes", owner), content_bytes)
        if project_id is not None and project_id != "global":
            self._bump_meta(conn, self._meta_key("bytes", f"project:{project_id}"),
                            content_bytes)

    # ---- policy gate -------------------------------------------------------------

    def _authorize(
        self,
        conn: sqlite3.Connection,
        ctx: MemoryActorContext,
        op: MemoryPermission,
        *,
        record: TrustedMemoryRecord | None = None,
        project_id: str | None = None,
        reason_code: str = "ok",
        detail: str = "",
    ) -> None:
        """Deny -> audit DENIED + raise MemoryDeniedError. Never relies on
        caller-supplied role/scope/ownership: everything comes from ctx."""
        if not isinstance(ctx, MemoryActorContext):
            raise MemoryDeniedError("untrusted_context", "ctx must be a MemoryActorContext")
        d = self._policy.allows(
            ctx.role, ctx.principal, op, record=record, project_id=project_id,
            in_run_scope=ctx.in_run_scope, project_role_fn=ctx.project_role_fn,
            initiator=ctx.initiator,
        )
        if not d.allow:
            self._audit(conn, ctx, op, MemoryAuditOutcome.DENIED, "policy_denied",
                        memory_id=record.memory_id if record else None,
                        detail=d.reason[:512])
            raise MemoryDeniedError("policy_denied", d.reason)
        scope = record.project_id if record is not None else project_id
        if (self._require_project_opt_in and scope not in (None, "global")
                and op in (MemoryPermission.CREATE, MemoryPermission.UPDATE)):
            row = conn.execute("SELECT * FROM projects WHERE project_id=?", (scope,)).fetchone()
            if row is None:
                raise MemoryDeniedError("policy_denied", "project memory is unavailable")
            project = project_from_fields(dict(row))
            settings = ProjectSettings.model_validate_json(project.settings_json)
            member = conn.execute(
                "SELECT role FROM project_members WHERE project_id=? AND principal_id=?",
                (scope, ctx.principal.id),
            ).fetchone()
            can_edit = (ctx.role is Role.OPERATOR
                        or (member is not None and member["role"] in ("owner", "member")))
            if (not can_edit or project.status is not ProjectStatus.ACTIVE
                    or not settings.memory_enabled):
                raise MemoryDeniedError("policy_denied", "project memory is unavailable")
        if detail:
            self._audit(conn, ctx, op, MemoryAuditOutcome.ALLOWED, reason_code,
                        memory_id=record.memory_id if record else None, detail=detail)

    # ---- public operations --------------------------------------------------------

    def create(
        self,
        ctx: MemoryActorContext,
        inp: MemoryRecordInput | dict[str, Any],
        *,
        origin: MemoryOrigin | None = None,
        trust: Trust | None = None,
        retrievable: bool = True,
    ) -> TrustedMemoryRecord:
        """Authorized create. Ownership is bound to ctx.principal (never
        caller-supplied). One atomic txn: quota + insert + revision + FTS + audit."""
        self._check_enabled()
        if isinstance(inp, dict):
            try:
                inp = MemoryRecordInput(**inp)
            except ValidationError as e:
                with self._txn() as conn:
                    self._audit(conn, ctx, MemoryPermission.CREATE,
                                MemoryAuditOutcome.VALIDATION_FAILED, "invalid_input")
                raise MemoryValidationError("invalid memory input") from e
        if not isinstance(inp, MemoryRecordInput):
            raise MemoryValidationError("inp must be MemoryRecordInput or dict")
        if inp.sensitivity is not Sensitivity.INTERNAL:
            raise MemoryValidationError("sensitive notes require the consent operation")
        if inp.content and _contains_secret(inp.content):
            with self._txn() as conn:
                self._audit(conn, ctx, MemoryPermission.CREATE,
                            MemoryAuditOutcome.VALIDATION_FAILED, "credential_refused")
            raise MemoryValidationError("credential-shaped content is refused")
        actor = ctx.principal
        if origin is None:
            origin = (MemoryOrigin.USER if actor.kind in ("user", "client")
                      else MemoryOrigin.AGENT_SUMMARY)
        if trust is None:
            trust = (Trust.USER_PROVIDED if actor.kind in ("user", "client")
                     else Trust.OPERATOR_APPROVED if actor.kind == "operator"
                     else Trust.UNVERIFIED)
        content_bytes = len(inp.content.encode("utf-8")) if inp.content else 0
        with self._txn() as conn:
            self._authorize(conn, ctx, MemoryPermission.CREATE, project_id=inp.project_id)
            if inp.source_ref and not self._source_accessible(conn, inp.source_ref, ctx):
                raise MemoryValidationError("source_ref not accessible to this principal")
            if content_bytes > self._limits.max_content_bytes:
                raise MemoryQuotaError("per-record byte limit reached")
            try:
                rec = mint_trusted_record(
                    actor=actor, inp=inp, now=self._now(), origin=origin,
                    trust=trust, retrievable=retrievable,
                )
            except (ValueError, MemoryContractError) as e:
                self._audit(conn, ctx, MemoryPermission.CREATE,
                            MemoryAuditOutcome.VALIDATION_FAILED, "mint_refused")
                raise MemoryValidationError(str(e)) from e
            try:
                self._enforce_limits(conn, rec.owner, rec.project_id, content_bytes)
            except MemoryQuotaError:
                self._audit(conn, ctx, MemoryPermission.CREATE, MemoryAuditOutcome.DENIED,
                            "quota_exceeded")
                raise
            self._insert_record(conn, ctx, rec, content_bytes, MemoryPermission.CREATE)
        return rec

    def _insert_record(
        self, conn: sqlite3.Connection, ctx: MemoryActorContext, rec: TrustedMemoryRecord,
        content_bytes: int, operation: MemoryPermission,
    ) -> None:
        conn.execute(_INSERT_SQL, self._record_values(rec))
        self._apply_quota_delta(conn, owner=rec.owner, project_id=rec.project_id,
                                content_bytes=content_bytes, records=1)
        self._insert_revision(conn, rec, changed_by=ctx.principal.id)
        if rec.retrievable:
            self._fts_insert(conn, rec.memory_id, rec.content)
        self._audit(conn, ctx, operation, MemoryAuditOutcome.ALLOWED, "created",
                    memory_id=rec.memory_id, integrity_sha256=rec.integrity_sha256)

    def create_sensitive(
        self, ctx: MemoryActorContext, request: SensitiveNoteRequest,
    ) -> TrustedMemoryRecord:
        """Store an explicitly consented personal note outside retrieval and exports."""
        self._check_enabled()
        if not self._sensitive_enabled:
            raise MemoryDisabledError("sensitive storage requires explicit opt-in")
        if not isinstance(ctx, MemoryActorContext) or ctx.role not in (Role.CLIENT, Role.OPERATOR):
            raise MemoryDeniedError("policy_denied", "sensitive notes require a human principal")
        request = SensitiveNoteRequest.model_validate(request.model_dump())
        if _contains_secret(request.content):
            raise MemoryValidationError("credential-shaped content is refused")
        content_bytes = len(request.content.encode())
        if content_bytes > self._limits.max_content_bytes:
            raise MemoryQuotaError("per-record byte limit reached")
        inp = MemoryRecordInput(
            memory_type=MemoryType.SEMANTIC, content=request.content,
            retention=RetentionPolicy.EXPIRING, expires_in_seconds=request.ttl_seconds,
            provenance={"consent": request.consent},
        )
        with self._txn() as conn:
            self._authorize(conn, ctx, MemoryPermission.CREATE)
            self._enforce_limits(conn, ctx.principal.id, None, content_bytes)
            initial = mint_trusted_record(
                actor=ctx.principal, inp=inp, now=self._now(),
                origin=MemoryOrigin.USER, trust=Trust.USER_PROVIDED, retrievable=False,
            )
            fields = initial.model_dump(mode="json")
            fields["sensitivity"] = Sensitivity.SENSITIVE.value
            fields["integrity_sha256"] = _recompute(fields)
            rec = _record_from_fields(fields)
            self._insert_record(conn, ctx, rec, content_bytes, MemoryPermission.CREATE)
            return rec

    def inspect_sensitive(
        self, ctx: MemoryActorContext, memory_id: str,
    ) -> TrustedMemoryRecord | None:
        """Explicit owner-only read. An expired note is logically purged."""
        self._check_enabled()
        if not self._sensitive_enabled:
            raise MemoryDisabledError("sensitive storage requires explicit opt-in")
        if not isinstance(ctx, MemoryActorContext) or ctx.role not in (Role.CLIENT, Role.OPERATOR):
            return None
        with self._txn() as conn:
            try:
                rec = self._load_record(conn, memory_id)
            except MemoryNotFoundError:
                return None
            if (rec.owner != ctx.principal.id or rec.sensitivity is not Sensitivity.SENSITIVE
                    or rec.state is not LifecycleState.ACTIVE):
                return None
            self._authorize(conn, ctx, MemoryPermission.READ, record=rec)
            if self._is_expired(rec):
                self._apply_expiry(conn, ctx, rec)
                return None
            self._audit(conn, ctx, MemoryPermission.READ, MemoryAuditOutcome.ALLOWED, "ok",
                        memory_id=rec.memory_id, integrity_sha256=rec.integrity_sha256)
            return rec

    def export_records(self, ctx: MemoryActorContext, memory_ids: tuple[str, ...]) -> bytes:
        """Export explicitly selected records in an atomic authorization snapshot."""
        self._check_enabled()
        if (not 1 <= len(memory_ids) <= MAX_TRANSFER_RECORDS
                or len(set(memory_ids)) != len(memory_ids)
                or any(not isinstance(i, str) or not MEMORY_ID_PATTERN.fullmatch(i)
                       for i in memory_ids)):
            raise MemoryValidationError("invalid transfer record selection")
        with self._txn() as conn:
            exported = []
            for memory_id in memory_ids:
                rec = self._load_record(conn, memory_id)
                self._authorize(conn, ctx, MemoryPermission.EXPORT, record=rec)
                if (rec.state is not LifecycleState.ACTIVE or self._is_expired(rec)
                        or rec.sensitivity is not Sensitivity.INTERNAL or not rec.retrievable
                        or rec.memory_type is MemoryType.PROCEDURAL or rec.content is None
                        or _contains_secret(rec.content)):
                    raise MemoryDeniedError("not_retrievable", "record is not export-eligible")
                exported.append(TransferRecord(
                    content=rec.content, memory_type=rec.memory_type, retention=rec.retention,
                    expires_at=rec.expires_at, source_digest=rec.integrity_sha256,
                ))
                self._audit(conn, ctx, MemoryPermission.EXPORT, MemoryAuditOutcome.ALLOWED,
                            "exported", memory_id=memory_id, integrity_sha256=rec.integrity_sha256)
            bundle = MemoryTransfer(records=exported).model_dump_json().encode()
            if len(bundle) > MAX_TRANSFER_BYTES:
                raise MemoryValidationError("transfer exceeds the byte limit")
            return bundle

    def import_records(
        self, ctx: MemoryActorContext, data: bytes, *, owner: Principal,
        project_id: str | None = None,
    ) -> tuple[str, ...]:
        """Import data as unverified, under an explicitly authorized destination."""
        self._check_enabled()
        if not isinstance(ctx, MemoryActorContext) or ctx.role is not Role.OPERATOR:
            raise MemoryDeniedError("policy_denied", "import is operator-only")
        if not isinstance(owner, Principal) or owner.kind not in ("operator", "user", "client"):
            raise MemoryValidationError("invalid import destination principal")
        if not isinstance(data, bytes) or len(data) > MAX_TRANSFER_BYTES:
            raise MemoryValidationError("invalid transfer size")
        try:
            bundle = MemoryTransfer.model_validate_json(data)
        except ValidationError as exc:
            raise MemoryValidationError("invalid transfer document") from exc
        canonical = _canonical(bundle.model_dump(mode="json")).encode()
        transfer_digest = hashlib.sha256(canonical).hexdigest()
        key_digest = hashlib.sha256(_canonical([owner.id, project_id, transfer_digest]).encode())
        key = f"memory_import:{key_digest.hexdigest()}"
        with self._txn() as conn:
            self._authorize(conn, ctx, MemoryPermission.IMPORT, project_id=project_id)
            if project_id not in (None, "global"):
                row = conn.execute(
                    "SELECT p.* FROM projects p JOIN project_members m "
                    "ON p.project_id=m.project_id WHERE p.project_id=? AND m.principal_id=? "
                    "AND m.role IN ('owner','member')", (project_id, owner.id),
                ).fetchone()
                if row is None:
                    raise MemoryDeniedError("policy_denied", "import destination is unavailable")
                project = project_from_fields(dict(row))
                settings = ProjectSettings.model_validate_json(project.settings_json)
                if project.status is not ProjectStatus.ACTIVE or not settings.memory_enabled:
                    raise MemoryDeniedError("policy_denied", "import destination is unavailable")
            prior = conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
            if prior is not None:
                return tuple(json.loads(prior["value"]))
            now = self._now()
            created = []
            for item in bundle.records:
                content_bytes = len(item.content.encode())
                if content_bytes > self._limits.max_content_bytes:
                    raise MemoryQuotaError("per-record byte limit reached")
                if _contains_secret(item.content):
                    raise MemoryValidationError("credential-shaped content is refused")
                seconds = (math.floor((item.expires_at - now).total_seconds())
                           if item.expires_at is not None else None)
                try:
                    inp = MemoryRecordInput(
                        memory_type=item.memory_type, content=item.content, project_id=project_id,
                        retention=item.retention, expires_in_seconds=seconds,
                        provenance={"transfer_sha256": transfer_digest,
                                    "source_digest": item.source_digest},
                    )
                except ValidationError as exc:
                    raise MemoryValidationError("invalid or expired transfer record") from exc
                rec = mint_trusted_record(
                    actor=owner, inp=inp, now=now, origin=MemoryOrigin.USER,
                    trust=Trust.UNVERIFIED, retrievable=True,
                )
                self._enforce_limits(conn, rec.owner, rec.project_id, content_bytes)
                self._insert_record(conn, ctx, rec, content_bytes, MemoryPermission.IMPORT)
                created.append(rec.memory_id)
            conn.execute("INSERT INTO meta(key,value) VALUES (?,?)", (key, _canonical(created)))
            return tuple(created)

    def _source_accessible(self, conn: sqlite3.Connection, source_id: str,
                           ctx: MemoryActorContext) -> bool:
        return source_accessible(conn, source_id, ctx.principal.id, self._now())

    def _insert_revision(
        self, conn: sqlite3.Connection, rec: TrustedMemoryRecord, *, changed_by: str | None = None
    ) -> None:
        conn.execute(
            "INSERT INTO memory_revisions (memory_id, revision, state, content, "
            "source_ref, provenance_json, updated_at, changed_by, integrity_sha256) "
            "VALUES (?,?,?,?,?,?,?,?,?)",
            (rec.memory_id, rec.revision, rec.state.value, rec.content, rec.source_ref,
             rec.provenance_json, rec.updated_at, changed_by or rec.owner, rec.integrity_sha256),
        )
        # bounded revision history: keep the newest max_revisions_per_memory
        conn.execute(
            "DELETE FROM memory_revisions WHERE memory_id=? AND revision NOT IN "
            "(SELECT revision FROM memory_revisions WHERE memory_id=? "
            "ORDER BY revision DESC LIMIT ?)",
            (rec.memory_id, rec.memory_id, self._limits.max_revisions_per_memory),
        )

    def _is_expired(self, rec: TrustedMemoryRecord) -> bool:
        if rec.expires_at is None:
            return False
        try:
            return datetime.fromisoformat(rec.expires_at) <= self._now()
        except ValueError:
            return True  # unparseable expiry fails closed

    def get(self, ctx: MemoryActorContext, memory_id: str) -> TrustedMemoryRecord | None:
        """Authorized get. Returns None for missing, unauthorized, non-active,
        non-retrievable or expired records (existence of unauthorized records is
        not leaked). Operator may inspect any state. Digest-verified load."""
        self._check_enabled()
        try:
            with self._txn() as conn:
                return self._get_inner(conn, ctx, memory_id)
        except MemoryCorruptionError:
            # audit the fail-closed corruption in a SEPARATE txn (the first one
            # rolled back with the raise)
            with self._txn() as conn:
                self._audit(conn, ctx, MemoryPermission.READ, MemoryAuditOutcome.DENIED,
                            "corruption_fail_closed", memory_id=memory_id)
            raise

    def _get_inner(self, conn: sqlite3.Connection, ctx: MemoryActorContext,
                   memory_id: str) -> TrustedMemoryRecord | None:
        try:
            rec = self._load_record(conn, memory_id)
        except MemoryNotFoundError:
            return None
        # lazy expiry against the TRUSTED clock (same txn as the read)
        if rec.state in (LifecycleState.ACTIVE, LifecycleState.ARCHIVED) \
                and self._is_expired(rec):
            rec = self._apply_expiry(conn, ctx, rec)
        if rec.sensitivity is Sensitivity.SENSITIVE:
            return None
        if ctx.role in (Role.AGENT, Role.SUPERVISOR):
            run_project = None if ctx.project_id == "global" else ctx.project_id
            record_project = None if rec.project_id == "global" else rec.project_id
            if (run_project != record_project
                    or (run_project is None and rec.owner != ctx.initiator)):
                return None
        d = self._policy.allows(
            ctx.role, ctx.principal, MemoryPermission.READ, record=rec,
            in_run_scope=ctx.in_run_scope, project_role_fn=ctx.project_role_fn,
            initiator=ctx.initiator,
        )
        if not d.allow:
            self._audit(conn, ctx, MemoryPermission.READ, MemoryAuditOutcome.DENIED,
                        "policy_denied", memory_id=memory_id, detail=d.reason[:512])
            return None
        if ctx.role.value != "operator" and (
                rec.state is not LifecycleState.ACTIVE
                or not rec.retrievable or not is_retrievable(rec.state)):
            self._audit(conn, ctx, MemoryPermission.READ, MemoryAuditOutcome.DENIED,
                        "not_retrievable", memory_id=memory_id)
            return None
        return rec

    def _apply_expiry(
        self, conn: sqlite3.Connection, ctx: MemoryActorContext | None, rec: TrustedMemoryRecord,
    ) -> TrustedMemoryRecord:
        fields = rec.model_dump(mode="json")
        fields["state"] = LifecycleState.EXPIRED.value
        fields["retrievable"] = False
        sensitive = rec.sensitivity is Sensitivity.SENSITIVE
        if sensitive:
            fields["content"] = None
        new = prepare_update(fields, expected_revision=rec.revision, updated_at=self._now_iso())
        self._write_record(conn, new)
        self._fts_delete(conn, rec.memory_id)
        if sensitive:
            conn.execute("DELETE FROM memory_revisions WHERE memory_id=?", (rec.memory_id,))
            self._apply_quota_delta(conn, owner=rec.owner, project_id=rec.project_id,
                                    content_bytes=-len((rec.content or "").encode()), records=0)
        else:
            self._insert_revision(conn, _record_from_fields(new))
        self._audit(conn, ctx, MemoryPermission.READ, MemoryAuditOutcome.ALLOWED,
                    "expired", memory_id=rec.memory_id, integrity_sha256=new["integrity_sha256"])
        return _record_from_fields(new)

    def update(
        self,
        ctx: MemoryActorContext,
        memory_id: str,
        inp: MemoryRecordInput | dict[str, Any],
        *,
        expected_revision: int,
    ) -> TrustedMemoryRecord:
        """Authorized update with EXACT optimistic concurrency. One winner per
        revision; losers get MemoryConflictError. No partial writes."""
        self._check_enabled()
        if isinstance(inp, dict):
            try:
                inp = MemoryRecordInput(**inp)
            except ValidationError as e:
                raise MemoryValidationError("invalid memory input") from e
        if not isinstance(inp, MemoryRecordInput):
            raise MemoryValidationError("invalid memory input")
        return self._update_record(ctx, memory_id, inp, expected_revision=expected_revision)

    def update_text(
        self, ctx: MemoryActorContext, memory_id: str, content: str, *, expected_revision: int,
    ) -> TrustedMemoryRecord:
        """Edit an active internal text record while preserving its metadata."""
        self._check_enabled()
        try:
            content = _check_text(content, max_bytes=MAX_CONTENT_BYTES, what="content")
        except ValueError as exc:
            raise MemoryValidationError("invalid memory text") from exc
        return self._update_record(ctx, memory_id, content, expected_revision=expected_revision)

    def _update_record(
        self, ctx: MemoryActorContext, memory_id: str, edit: MemoryRecordInput | str,
        *, expected_revision: int,
    ) -> TrustedMemoryRecord:
        with self._txn() as conn:
            rec = self._load_record(conn, memory_id)  # raises NotFound/Corruption
            if rec.state in (LifecycleState.ACTIVE, LifecycleState.ARCHIVED) \
                    and self._is_expired(rec):
                rec = self._apply_expiry(conn, ctx, rec)
            self._authorize(conn, ctx, MemoryPermission.UPDATE, record=rec)
            if rec.state is not LifecycleState.ACTIVE:
                self._audit(conn, ctx, MemoryPermission.UPDATE, MemoryAuditOutcome.DENIED,
                            "not_active", memory_id=memory_id)
                raise MemoryDeniedError("not_active", "only active memories can be updated")
            if isinstance(edit, str):
                if rec.sensitivity is not Sensitivity.INTERNAL or rec.content is None:
                    raise MemoryDeniedError("policy_denied", "record is not editable internal text")
                content = edit
            else:
                if edit.memory_type is not rec.memory_type:
                    raise MemoryValidationError("memory_type is immutable")
                if edit.sensitivity is not rec.sensitivity:
                    raise MemoryValidationError("sensitivity cannot change via update")
                if edit.project_id != rec.project_id:
                    raise MemoryValidationError("project scope is immutable")
                content = edit.content
            if content and _contains_secret(content):
                self._audit(conn, ctx, MemoryPermission.UPDATE,
                            MemoryAuditOutcome.VALIDATION_FAILED, "credential_refused",
                            memory_id=memory_id,
                            detail="content matches a known credential shape")
                raise MemoryValidationError("credential-shaped content is refused")
            try:
                check_expected_revision(rec.revision, expected_revision)
            except Exception as e:
                self._audit(conn, ctx, MemoryPermission.UPDATE, MemoryAuditOutcome.DENIED,
                            "revision_conflict", memory_id=memory_id)
                raise MemoryConflictError(str(e)) from e
            fields = rec.model_dump(mode="json")
            fields["content"] = content
            if isinstance(edit, MemoryRecordInput):
                if edit.source_ref and not source_accessible(
                    conn, edit.source_ref, rec.owner, self._now()
                ):
                    raise MemoryValidationError("source_ref not accessible to the record owner")
                fields["source_ref"] = edit.source_ref
                fields["provenance_json"] = _canonical(edit.provenance)
                fields["retention"] = edit.retention.value
                fields["expires_at"] = (
                    (self._now() + _delta(edit.expires_in_seconds)).isoformat()
                    if edit.retention.value == "expiring" else None
                )
                if (rec.origin is MemoryOrigin.AGENT_SUMMARY and rec.trust is Trust.UNVERIFIED
                        and "consolidation" in json.loads(rec.provenance_json)):
                    # An ordinary edit cannot replace the reviewed lineage or
                    # extend the retention inherited from consolidation sources.
                    fields["provenance_json"] = rec.provenance_json
                    fields["expires_at"] = min(
                        (value for value in (rec.expires_at, fields["expires_at"]) if value),
                        default=None, key=datetime.fromisoformat,
                    )
                    if fields["expires_at"] is not None:
                        fields["retention"] = RetentionPolicy.EXPIRING.value
            new = prepare_update(fields, expected_revision=expected_revision,
                                 updated_at=self._now_iso())
            return self._persist_edit(conn, ctx, rec, new,
                                      MemoryPermission.UPDATE, "updated")

    def _persist_edit(
        self, conn: sqlite3.Connection, ctx: MemoryActorContext, rec: TrustedMemoryRecord,
        fields: dict[str, Any], op: MemoryPermission, reason: str,
    ) -> TrustedMemoryRecord:
        edited = _record_from_fields(fields)
        old_bytes = len((rec.content or "").encode())
        new_bytes = len((edited.content or "").encode())
        if new_bytes > self._limits.max_content_bytes:
            raise MemoryQuotaError("per-record byte limit reached")
        delta = new_bytes - old_bytes
        self._enforce_byte_limits(conn, rec.owner, rec.project_id, delta)
        self._write_record(conn, fields)
        self._apply_quota_delta(conn, owner=rec.owner, project_id=rec.project_id,
                                content_bytes=delta, records=0)
        self._fts_delete(conn, rec.memory_id)
        if edited.retrievable:
            self._fts_insert(conn, rec.memory_id, edited.content)
        self._insert_revision(conn, edited, changed_by=ctx.principal.id)
        self._audit(conn, ctx, op, MemoryAuditOutcome.ALLOWED, reason,
                    memory_id=rec.memory_id, integrity_sha256=edited.integrity_sha256)
        return edited

    def _consolidation_sources(
        self, conn: sqlite3.Connection, ctx: MemoryActorContext, request: ConsolidationRequest,
    ) -> tuple[list[TrustedMemoryRecord], str | None]:
        self._check_enabled()
        if not self._consolidation_enabled:
            raise MemoryDisabledError("consolidation requires explicit opt-in")
        if not isinstance(ctx, MemoryActorContext) or ctx.role is not Role.OPERATOR:
            raise MemoryDeniedError("policy_denied", "consolidation is operator-only")
        if _contains_secret(request.summary) or _contains_secret(request.review_note):
            raise MemoryValidationError("credential-shaped consolidation text is refused")
        records = []
        for ref in request.sources:
            rec = self._load_record(conn, ref.memory_id)
            self._authorize(conn, ctx, MemoryPermission.CONSOLIDATE, record=rec)
            if rec.revision != ref.revision:
                raise MemoryConflictError("a consolidation source changed since review")
            if (rec.state is not LifecycleState.ACTIVE or self._is_expired(rec)
                    or not rec.retrievable or not rec.content
                    or rec.sensitivity is not Sensitivity.INTERNAL
                    or rec.memory_type in (MemoryType.PREFERENCE, MemoryType.PROCEDURAL)):
                raise MemoryValidationError("ineligible consolidation source")
            if records and (rec.owner, rec.project_id) != (records[0].owner, records[0].project_id):
                raise MemoryDeniedError("policy_denied", "consolidation cannot combine scopes")
            records.append(rec)
        project_id = records[0].project_id
        if project_id in (None, "global"):
            return records, None
        row = conn.execute("SELECT * FROM projects WHERE project_id=?", (project_id,)).fetchone()
        if row is None:
            raise MemoryDeniedError("policy_denied", "consolidation project is unavailable")
        project = project_from_fields(dict(row))
        settings = ProjectSettings.model_validate_json(project.settings_json)
        if (project.status is not ProjectStatus.ACTIVE or not settings.memory_enabled
                or not settings.consolidation_enabled):
            raise MemoryDeniedError("policy_denied", "consolidation is disabled in this project")
        return records, project.integrity_sha256

    def _consolidation_digest(
        self, ctx: MemoryActorContext, request: ConsolidationRequest,
        records: list[TrustedMemoryRecord], project_digest: str | None,
    ) -> str:
        data = ["geosgan-memory-consolidation-v1", ctx.principal.id,
                request.model_dump(mode="json"), project_digest,
                [rec.integrity_sha256 for rec in records]]
        return hashlib.sha256(_canonical(data).encode()).hexdigest()

    def preview_consolidation(self, ctx: MemoryActorContext, request: ConsolidationRequest) -> str:
        """Return the digest for an operator's explicit review of this exact proposal."""
        request = ConsolidationRequest.model_validate(request.model_dump())
        with self._read_txn() as conn:
            records, project = self._consolidation_sources(conn, ctx, request)
            return self._consolidation_digest(ctx, request, records, project)

    def apply_consolidation(
        self, ctx: MemoryActorContext, request: ConsolidationRequest, *, approved_digest: str,
    ) -> TrustedMemoryRecord:
        """Apply an operator-approved summary, preserving source and revision history."""
        request = ConsolidationRequest.model_validate(request.model_dump())
        with self._txn() as conn:
            records, project = self._consolidation_sources(conn, ctx, request)
            digest = self._consolidation_digest(ctx, request, records, project)
            if approved_digest != digest:
                raise MemoryDeniedError("approval_mismatch", "review digest does not match")
            target = records[0]
            expiry = min((rec.expires_at for rec in records if rec.expires_at), default=None,
                         key=datetime.fromisoformat)
            provenance = {
                "consolidation": digest,
                "disposition": request.disposition,
                "review_note": request.review_note,
                "sources": [[r.memory_id, r.revision, r.integrity_sha256] for r in records],
            }
            fields = target.model_dump(mode="json")
            fields.update(
                content=request.summary, source_ref=None, provenance_json=_canonical(provenance),
                origin=MemoryOrigin.AGENT_SUMMARY.value, trust=Trust.UNVERIFIED.value,
                expires_at=expiry, retention=(RetentionPolicy.EXPIRING.value
                                              if expiry else target.retention.value),
            )
            fields = prepare_update(fields, expected_revision=target.revision,
                                    updated_at=self._now_iso())
            consolidated = self._persist_edit(
                conn, ctx, target, fields, MemoryPermission.CONSOLIDATE, request.disposition,
            )
            record_consolidation_edges(
                conn, request.sources, consolidated.memory_id, consolidated.revision,
            )
            return consolidated

    def _redact_derived_summaries(
        self, conn: sqlite3.Connection, ctx: MemoryActorContext,
        source: TrustedMemoryRecord, operation: MemoryPermission,
    ) -> None:
        """Remove affected revisions in the source disposal transaction.

        Later revisions of a dependent record are conservatively affected
        because an edit may have preserved text from the source. Earlier
        independent revisions remain intact.
        """
        affected = conn.execute(
            "WITH RECURSIVE affected(id, revision) AS ("
            "  VALUES (?, 1) UNION "
            "  SELECT e.target_id, e.target_revision FROM memory_consolidation_edges e "
            "  JOIN affected a ON e.source_id=a.id AND e.source_revision >= a.revision"
            ") SELECT id, MIN(revision) AS first_revision FROM affected "
            "WHERE id <> ? GROUP BY id",
            (source.memory_id, source.memory_id),
        ).fetchall()
        for row in affected:
            derived = self._load_record(conn, row["id"])
            if (derived.owner, derived.project_id) != (source.owner, source.project_id):
                raise MemoryCorruptionError("consolidation dependency crosses a memory scope")
            if row["first_revision"] > derived.revision:
                raise MemoryCorruptionError("consolidation dependency references a future revision")
            fields = derived.model_dump(mode="json")
            fields.update(content=None, source_ref=None, provenance_json="{}", retrievable=False)
            if derived.state is LifecycleState.ACTIVE:
                fields["state"] = LifecycleState.ARCHIVED.value
            new = prepare_update(fields, expected_revision=derived.revision,
                                 updated_at=self._now_iso())
            self._write_record(conn, new)
            self._fts_delete(conn, derived.memory_id)
            conn.execute("DELETE FROM memory_revisions WHERE memory_id=? AND revision >= ?",
                         (derived.memory_id, row["first_revision"]))
            self._apply_quota_delta(
                conn, owner=derived.owner, project_id=derived.project_id,
                content_bytes=-len((derived.content or "").encode("utf-8")), records=0,
            )
            self._audit(conn, ctx, operation, MemoryAuditOutcome.ALLOWED, "derived_source_removed",
                        memory_id=derived.memory_id, integrity_sha256=new["integrity_sha256"])

    def transition(
        self,
        ctx: MemoryActorContext,
        memory_id: str,
        target: LifecycleState,
        *,
        expected_revision: int,
    ) -> TrustedMemoryRecord | None:
        """Authorized lifecycle transition (archive / forget / delete / expire).
        Semantics:
        - archive: state=archived, content kept, removed from index, not retrievable
        - forget:  state=forgotten, content NULLed, revisions + index purged
                   (raw content not retained), tombstone row kept
        - delete:  row removed (revisions cascade), index purged, audit keeps
                   id+digest only
        - expire:  state=expired, content kept, removed from index, not retrievable
        """
        self._check_enabled()
        target = LifecycleState(target)
        op = {
            LifecycleState.ARCHIVED: MemoryPermission.ARCHIVE,
            LifecycleState.FORGOTTEN: MemoryPermission.FORGET,
            LifecycleState.DELETED: MemoryPermission.DELETE,
            LifecycleState.EXPIRED: MemoryPermission.ARCHIVE,  # system expiry
        }[target]
        with self._txn() as conn:
            rec = self._load_record(conn, memory_id)
            if (rec.state in (LifecycleState.ACTIVE, LifecycleState.ARCHIVED)
                    and self._is_expired(rec) and target is LifecycleState.ARCHIVED):
                rec = self._apply_expiry(conn, ctx, rec)
            self._authorize(conn, ctx, op, record=rec)
            try:
                validate_transition(rec.state, target)
                check_expected_revision(rec.revision, expected_revision)
            except Exception as e:
                self._audit(conn, ctx, op, MemoryAuditOutcome.DENIED,
                            "invalid_transition" if "transition" in str(e) else "revision_conflict",
                            memory_id=memory_id)
                if "transition" in str(e):
                    raise MemoryValidationError(str(e)) from e
                raise MemoryConflictError(str(e)) from e
            if rec.sensitivity is Sensitivity.SENSITIVE:
                if target is LifecycleState.ARCHIVED:
                    raise MemoryValidationError("sensitive notes cannot be archived")
                if target is LifecycleState.EXPIRED:
                    return self._apply_expiry(conn, ctx, rec)
            if target in (LifecycleState.DELETED, LifecycleState.FORGOTTEN):
                self._redact_derived_summaries(conn, ctx, rec, op)
            if target is LifecycleState.DELETED:
                old_bytes = len(rec.content.encode("utf-8")) if rec.content else 0
                self._fts_delete(conn, memory_id)
                conn.execute("DELETE FROM memories WHERE memory_id=?", (memory_id,))
                self._apply_quota_delta(conn, owner=rec.owner, project_id=rec.project_id,
                                        content_bytes=-old_bytes, records=-1)
                # revisions cascade (FK ON DELETE CASCADE)
                self._audit(conn, ctx, op, MemoryAuditOutcome.ALLOWED, "deleted",
                            memory_id=memory_id, integrity_sha256=rec.integrity_sha256)
                return None
            fields = rec.model_dump(mode="json")
            new = prepare_update(fields, expected_revision=expected_revision,
                                 updated_at=self._now_iso())
            new["state"] = target.value
            new["retrievable"] = target is LifecycleState.ACTIVE
            if target is LifecycleState.FORGOTTEN:
                old_bytes = len(rec.content.encode("utf-8")) if rec.content else 0
                new["content"] = None
                new["source_ref"] = None
                new["provenance_json"] = "{}"
                self._apply_quota_delta(conn, owner=rec.owner, project_id=rec.project_id,
                                        content_bytes=-old_bytes, records=0)
            new["integrity_sha256"] = _recompute(new)
            self._write_record(conn, new)
            self._fts_delete(conn, memory_id)
            if target is LifecycleState.FORGOTTEN:
                conn.execute("DELETE FROM memory_revisions WHERE memory_id=?", (memory_id,))
            else:
                self._insert_revision(conn, _record_from_fields(new))
            self._audit(conn, ctx, op, MemoryAuditOutcome.ALLOWED, target.value,
                        memory_id=memory_id, integrity_sha256=new["integrity_sha256"])
        return _record_from_fields(new)

    def sweep_expired(self, ctx: MemoryActorContext, *, batch: int | None = None) -> int:
        """Bounded expiration sweep (explicit call; NO background sweeper).
        Transitions active/archived rows past expires_at to expired, using the
        trusted clock. Returns the number swept."""
        self._check_enabled()
        if batch is not None and (type(batch) is not int or batch < 1):
            raise MemoryValidationError("expiration sweep batch must be a positive integer")
        batch = self._limits.sweep_batch if batch is None else min(batch, self._limits.sweep_batch)
        swept = 0
        with self._txn() as conn:
            rows = conn.execute(
                "SELECT memory_id FROM memories WHERE state IN ('active','archived') "
                "AND julianday(expires_at) <= julianday(?) "
                "ORDER BY julianday(expires_at), memory_id LIMIT ?", (self._now_iso(), batch)
            ).fetchall()
            for r in rows:
                rec = self._load_record(conn, r["memory_id"])
                if not self._is_expired(rec):
                    continue
                self._authorize(conn, ctx, MemoryPermission.ARCHIVE, record=rec,
                                reason_code="sweep")
                validate_transition(rec.state, LifecycleState.EXPIRED)
                self._apply_expiry(conn, ctx, rec)
                swept += 1
        return swept

    def list(
        self,
        ctx: MemoryActorContext,
        *,
        project_id: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[TrustedMemoryRecord]:
        """Bounded, authorization-pre-filtered listing. Default: the caller's
        OWN global-scope active+retrievable, unexpired records. With project_id:
        project listing, allowed only if the membership oracle permits.
        Non-active / non-retrievable / expired records are never returned."""
        self._check_enabled()
        limit = max(1, min(limit, self._limits.max_list))
        offset = max(0, offset)
        now_iso = self._now_iso()
        run_actor = ctx.role in (Role.AGENT, Role.SUPERVISOR)
        if run_actor and project_id != ctx.project_id:
            return []
        with self._txn() as conn:
            decision = self._policy.allows(
                ctx.role, ctx.principal, MemoryPermission.SEARCH, project_id=project_id,
                in_run_scope=ctx.in_run_scope, project_role_fn=ctx.project_role_fn,
                initiator=ctx.initiator,
            )
            if not decision.allow:
                self._audit(conn, ctx, MemoryPermission.SEARCH, MemoryAuditOutcome.DENIED,
                            "policy_denied", detail=decision.reason[:512])
                return []
            rows = conn.execute(
                "SELECT * FROM memories WHERE "
                "((? IS NULL AND (project_id IS NULL OR project_id='global')) OR project_id=?) "
                "AND (? OR owner=?) AND (? OR memory_type!='procedural') "
                "AND sensitivity='internal' AND state='active' AND retrievable=1 "
                "AND (expires_at IS NULL OR expires_at>?) ORDER BY memory_id LIMIT ? OFFSET ?",
                (project_id, project_id, project_id is not None,
                 ctx.principal.id, ctx.role is Role.OPERATOR, now_iso, limit, offset),
            ).fetchall()
            out = []
            for row in rows:
                try:
                    out.append(trusted_record_from_fields(self._row_to_fields(row)))
                except MemoryContractError as e:
                    raise MemoryCorruptionError(str(e)) from e
            return out

    def verify_counters(self) -> dict[str, Any]:
        """Detect quota-counter drift (crash/tampering) by recomputing from the
        base table. Returns per-scope {stored, actual, drift}."""
        with self._lock:
            conn = self._conn
            out: dict[str, Any] = {
                "global_count": {
                    "stored": self._meta_int(conn, self._meta_key("count", "global")),
                    "actual": conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]},
            }
            for r in conn.execute(
                    "SELECT owner, COUNT(*) c, "
                    "COALESCE(SUM(length(CAST(content AS BLOB))),0) b "
                    "FROM memories GROUP BY owner"):
                o = r["owner"]
                out[f"count:{o}"] = {"stored": self._meta_int(conn, self._meta_key("count", o)),
                                     "actual": r["c"]}
                out[f"bytes:{o}"] = {"stored": self._meta_int(conn, self._meta_key("bytes", o)),
                                     "actual": r["b"]}
            for r in conn.execute(
                    "SELECT project_id, COALESCE(SUM(length(CAST(content AS BLOB))),0) b "
                    "FROM memories WHERE project_id IS NOT NULL AND project_id != 'global' "
                    "GROUP BY project_id"):
                pr = r["project_id"]
                out[f"bytes:project:{pr}"] = {
                    "stored": self._meta_int(conn, self._meta_key("bytes", f"project:{pr}")),
                    "actual": r["b"]}
            out["drift"] = any(v["stored"] != v["actual"] for v in out.values()
                               if isinstance(v, dict) and "stored" in v)
            return out

    def repair_counters(self, ctx: MemoryActorContext) -> bool:
        """Operator-only: recompute all quota counters from the base table in
        one atomic txn. Returns True if drift was found and repaired."""
        self._check_enabled()
        if not isinstance(ctx, MemoryActorContext) or ctx.role is not Role.OPERATOR:
            raise MemoryDeniedError("policy_denied", "counter repair is operator-only")
        with self._txn() as conn:
            if not self.verify_counters()["drift"]:
                return False
            conn.execute("DELETE FROM meta WHERE key LIKE 'mem_%'")
            conn.execute(
                "INSERT INTO meta (key, value) VALUES (?, ?)",
                (self._meta_key("count", "global"),
                 str(conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0])))
            for r in conn.execute(
                    "SELECT owner, COUNT(*) c, "
                    "COALESCE(SUM(length(CAST(content AS BLOB))),0) b "
                    "FROM memories GROUP BY owner"):
                conn.execute("INSERT INTO meta (key, value) VALUES (?, ?)",
                             (self._meta_key("count", r["owner"]), str(r["c"])))
                conn.execute("INSERT INTO meta (key, value) VALUES (?, ?)",
                             (self._meta_key("bytes", r["owner"]), str(r["b"])))
            for r in conn.execute(
                    "SELECT project_id, COALESCE(SUM(length(CAST(content AS BLOB))),0) b "
                    "FROM memories WHERE project_id IS NOT NULL AND project_id != 'global' "
                    "GROUP BY project_id"):
                conn.execute("INSERT INTO meta (key, value) VALUES (?, ?)",
                             (self._meta_key("bytes", f"project:{r['project_id']}"),
                              str(r["b"])))
            self._audit(conn, ctx, MemoryPermission.CONSOLIDATE,
                        MemoryAuditOutcome.ALLOWED, "rebuild_index")
        return True

    def stats(self) -> dict[str, Any]:
        """Bounded metadata-only statistics (no content)."""
        with self._lock:
            conn = self._conn
            by_state = {
                r["state"]: r["n"] for r in conn.execute(
                    "SELECT state, COUNT(*) AS n FROM memories GROUP BY state")
            }
            content_bytes = conn.execute(
                "SELECT COALESCE(SUM(length(CAST(content AS BLOB))),0) FROM memories"
            ).fetchone()[0]
            revisions = conn.execute("SELECT COUNT(*) FROM memory_revisions").fetchone()[0]
            audit = conn.execute("SELECT COUNT(*) FROM memory_audit").fetchone()[0]
            page = conn.execute("PRAGMA page_count").fetchone()[0]
            psize = conn.execute("PRAGMA page_size").fetchone()[0]
            db_bytes = page * psize
            wal_bytes = shm_bytes = 0
            if self.path != ":memory:":
                import os as _os

                for suffix, attr in (("-wal", "wal_bytes"), ("-shm", "shm_bytes")):
                    try:
                        if attr == "wal_bytes":
                            wal_bytes = _os.path.getsize(self.path + suffix)
                        else:
                            shm_bytes = _os.path.getsize(self.path + suffix)
                    except OSError:
                        pass
            return {
                "enabled": self.enabled, "fts": self._fts, "by_state": by_state,
                "content_bytes": content_bytes, "revisions": revisions,
                "audit_rows": audit, "db_bytes": db_bytes,
                "wal_bytes": wal_bytes, "shm_bytes": shm_bytes,
                "total_bytes": db_bytes + wal_bytes + shm_bytes,
            }

    # ---- low-level write helpers -------------------------------------------------

    def _write_record(self, conn: sqlite3.Connection, fields: dict[str, Any]) -> None:
        cols = list(_RECORD_COLS)
        conn.execute(
            "UPDATE memories SET " + ",".join(f"{c}=?" for c in cols) + " WHERE memory_id=?",
            [fields[c] for c in cols] + [fields["memory_id"]],
        )


# ---- module helpers -------------------------------------------------------------


def source_accessible(conn: sqlite3.Connection, source_id: str, principal_id: str,
                      now: datetime) -> bool:
    """Shared trusted check: a source reference is a provenance pointer only.
    Accessible only if the source exists, is not expired (trusted clock), and
    is either team-visible or owned by a run of this principal. Cross-owner
    run-scoped sources are refused.

    M4B-A1: run ownership is the DURABLE runs.owner column (v15), never the
    temporary execution lease (lease_owner is cleared on terminal states and
    changes on takeover — it must not imply data ownership)."""
    row = conn.execute(
        "SELECT s.visibility, s.expires_at, s.run_id FROM sources s "
        "WHERE s.source_id=?", (source_id,)
    ).fetchone()
    if row is None:
        return False
    if row["expires_at"] is not None:
        try:
            if datetime.fromisoformat(row["expires_at"]) <= now:  # trusted clock
                return False
        except ValueError:
            return False
    if row["visibility"] == "team":
        return True
    run_id = row["run_id"]
    if not run_id:
        return False
    owned = conn.execute(
        "SELECT 1 FROM runs WHERE run_id=? AND owner=?",
        (run_id, principal_id),
    ).fetchone()
    return owned is not None


def _contains_secret(text: str) -> bool:
    """Best-effort credential exclusion reusing the existing redactor patterns.
    Regex CANNOT catch every secret shape — a mitigation, not a boundary."""
    return any(p.search(text) for p in _SECRET_PATTERNS)


def _system_actor(actor: str) -> str:
    # audit actor must match the principal pattern; internal sweeps use a system id
    if actor.startswith(("operator:", "user:", "agent:", "supervisor:", "client:")):
        return actor
    return "system:store"


def _recompute(fields: dict[str, Any]) -> str:
    from .contracts import integrity_digest

    return integrity_digest({k: v for k, v in fields.items() if k != "integrity_sha256"})


def _record_from_fields(fields: dict[str, Any]) -> TrustedMemoryRecord:
    return trusted_record_from_fields(fields)


def _canonical(obj: Any) -> str:
    from .contracts import canonical_json

    return canonical_json(obj)


def _delta(seconds: int | None):
    from datetime import timedelta

    return timedelta(seconds=seconds or 0)
