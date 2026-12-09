"""v0.10.0 M2: schema v14 migration, backup/restore, durable MemoryStore,
FTS5 foundation, retention/limits, and the M1 residual security review.

Pure offline tests — no network, no model calls, synthetic data only.
"""

from __future__ import annotations

import os
import sqlite3
import subprocess
import sys
import threading
import time
from datetime import UTC, datetime, timedelta

import pytest

from geosgan_hive import checkpoints
from geosgan_hive.checkpoints import SCHEMA_VERSION, CheckpointStore
from geosgan_hive.memory import (
    LifecycleState,
    MemoryActorContext,
    MemoryAuditOutcome,
    MemoryContractError,
    MemoryOrigin,
    MemoryPermission,
    MemoryRecordInput,
    MemoryType,
    Principal,
    Trust,
    TrustedMemoryRecord,
    backup_database,
    mint_trusted_record,
    restore_database,
    trusted_record_from_fields,
    verify_backup,
)
from geosgan_hive.memory.backup import BackupError
from geosgan_hive.memory.store import (
    MemoryConflictError,
    MemoryCorruptionError,
    MemoryDeniedError,
    MemoryDisabledError,
    MemoryError,
    MemoryLimits,
    MemoryQuotaError,
    MemoryStore,
    MemoryValidationError,
)

NOW = datetime(2026, 2, 2, 12, 0, 0, tzinfo=UTC)


def ctx(kind: str, name: str, **kw) -> MemoryActorContext:
    return MemoryActorContext.for_principal(Principal(kind=kind, name=name), **kw)


ALICE = lambda: ctx("user", "alice")  # noqa: E731
BOB = lambda: ctx("user", "bob")  # noqa: E731
OP = lambda: ctx("operator", "root")  # noqa: E731
AGENT = lambda: ctx("agent", "a1", run_id="run_1", initiator="user:alice")  # noqa: E731


def make_pair(tmp_path, name="h.db", enabled=True, clock=None, limits=None,
              require_fts=None, store=None):
    p = str(tmp_path / name)
    cp = store or CheckpointStore(p)
    ms = MemoryStore(store=cp, enabled=enabled, clock=clock or (lambda: NOW),
                     limits=limits, require_fts=require_fts)
    return cp, ms, p


def make_v13_fixture(tmp_path, name="legacy.db") -> str:
    """A realistic v13 database: run, source, approval, ledger row, quota
    reservation, api reservation and application metadata (apitoken)."""
    p = str(tmp_path / name)
    cp = CheckpointStore(p)
    cp.create_run(run_id="run_legacy1", owner="owner1", task="do thing",
                  agent="supervisor", model="fake")
    conn = cp._conn
    conn.execute(
        "INSERT INTO sources (source_id, run_id, agent_id, origin_kind, source_type,"
        " provider, locator, retrieved_at, content_sha256, created_at) VALUES"
        " ('src_abcd1234','run_legacy1','sup','trusted_runtime','web_page','wikipedia',"
        " 'https://example.test/x','2026-01-01T00:00:00+00:00', ?, '2026-01-01T00:00:00+00:00')",
        ("ab" * 32,),
    )
    conn.execute(
        "INSERT INTO approvals (approval_id, run_id, agent, tool, operation, args_json,"
        " args_sha256, preview, status, requested_at, expires_at) VALUES"
        " ('appr1','run_legacy1','a','t','op','{}',?,'p','pending',"
        " '2026-01-01T00:00:00+00:00','2026-01-02T00:00:00+00:00')",
        ("cd" * 32,),
    )
    conn.execute(
        "INSERT INTO tool_executions (execution_id, run_id, agent, tool, args_sha256,"
        " status, requested_at) VALUES ('exec1','run_legacy1','a','t',?,'finished',"
        " '2026-01-01T00:00:00+00:00')",
        ("ef" * 32,),
    )
    conn.execute(
        "INSERT INTO quota_reservations (dispatch_id, pool, anchor_iso, items_json,"
        " limits_json, policy_hash, run_id, status, created_at) VALUES"
        " ('disp1','default','2026-01-01T00:00:00+00:00','[]','{}','ph','run_legacy1',"
        " 'reserved','2026-01-01T00:00:00+00:00')"
    )
    conn.execute(
        "INSERT INTO api_reservations (reservation_id, provider, endpoint_id,"
        " operation_id, request_sha256, max_wire_bytes, run_id, status, created_at)"
        " VALUES ('res1','p','e','o',?,'100','run_legacy1','reserved',"
        " '2026-01-01T00:00:00+00:00')",
        ("12" * 32,),
    )
    conn.execute("INSERT INTO meta (key, value) VALUES ('apitoken:deadbeef', "
                 "'{\"role\": \"operator\"}')")
    conn.commit()
    # downgrade to a genuine v13 file: memory tables absent, version 13
    conn.execute("UPDATE meta SET value='13' WHERE key='schema_version'")
    for t in ("memories", "memory_revisions", "memory_audit", "memories_fts"):
        conn.execute(f"DROP TABLE IF EXISTS {t}")
    conn.commit()
    conn.close()
    return p


def meta_version(path: str) -> str:
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        return conn.execute(
            "SELECT value FROM meta WHERE key='schema_version'").fetchone()[0]
    finally:
        conn.close()


def tables(path: str) -> set[str]:
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        return {r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'")}
    finally:
        conn.close()


# ============================ A. M1 residual review =============================


def test_trusted_record_deserialization_guards():
    rec = mint_trusted_record(
        actor=Principal(kind="user", name="alice"),
        inp=MemoryRecordInput(memory_type=MemoryType.SEMANTIC, content="x"),
        now=NOW, origin=MemoryOrigin.USER, trust=Trust.USER_PROVIDED, retrievable=True)
    dump = rec.model_dump(mode="json")
    with pytest.raises(MemoryContractError):
        TrustedMemoryRecord.model_validate(dump)
    with pytest.raises(MemoryContractError):
        TrustedMemoryRecord.model_validate_json(rec.model_dump_json())
    with pytest.raises(MemoryContractError):
        TrustedMemoryRecord.model_construct(**dump)
    with pytest.raises(MemoryContractError):
        rec.model_copy(update={"content": "evil"})
    # the trusted load path verifies the digest first
    assert trusted_record_from_fields(dump) == rec
    bad = dict(dump, content="tampered")
    with pytest.raises(MemoryContractError, match="digest"):
        trusted_record_from_fields(bad)


def test_actor_context_not_deserializable():
    with pytest.raises(MemoryContractError):
        MemoryActorContext.model_validate({"principal": {"kind": "user", "name": "a"}})
    with pytest.raises(MemoryContractError):
        MemoryActorContext.model_construct(principal=Principal(kind="user", name="a"))
    c = MemoryActorContext.for_principal(
        Principal(kind="agent", name="a1"), run_id="r", initiator="user:alice")
    assert c.role.value == "agent" and c.in_run_scope  # role derived, not supplied


def test_mutable_provenance_cannot_invalidate_minted_record():
    inp = MemoryRecordInput(memory_type=MemoryType.SEMANTIC, content="x",
                            provenance={"k": "v"})
    rec = mint_trusted_record(actor=Principal(kind="user", name="alice"), inp=inp,
                              now=NOW, origin=MemoryOrigin.USER,
                              trust=Trust.USER_PROVIDED, retrievable=True)
    inp.provenance["k"] = "MUTATED"  # nested dict is mutable on the INPUT...
    # ...but the trusted record serialized at mint time: digest still valid
    assert trusted_record_from_fields(rec.model_dump(mode="json")) == rec
    assert rec.provenance_json == '{"k":"v"}'


def test_principal_canonical_roundtrip_and_no_collisions():
    for kind in ("operator", "user", "agent", "supervisor", "client"):
        p = Principal(kind=kind, name="aB_1.-x")
        assert Principal.parse(p.id) == p
    # token digests and ambiguous forms are not principals
    for bad in ("a" * 64, "user:alice:extra", "USER:alice", "user:", ":alice"):
        with pytest.raises(ValueError):
            Principal.parse(bad)


def test_audit_reason_codes_structured():
    from geosgan_hive.memory import build_audit_event
    ev = build_audit_event(now=NOW, op=MemoryPermission.CREATE, actor="user:alice",
                           outcome=MemoryAuditOutcome.ALLOWED, reason_code="created")
    assert ev.reason_code == "created"
    from pydantic import ValidationError
    with pytest.raises(ValidationError):
        build_audit_event(now=NOW, op=MemoryPermission.CREATE, actor="user:alice",
                          outcome=MemoryAuditOutcome.ALLOWED,
                          reason_code="Bad Code!")


def test_expiration_uses_trusted_clock_only(tmp_path):
    now = [NOW]
    cp, ms, _ = make_pair(tmp_path, clock=lambda: now[0])
    rec = ms.create(ALICE(), {"memory_type": "episodic", "content": "temp",
                              "retention": "expiring", "expires_in_seconds": 60})
    assert ms.get(ALICE(), rec.memory_id) is not None
    now[0] = NOW + timedelta(seconds= 3600)  # only the store clock matters
    assert ms.get(ALICE(), rec.memory_id) is None
    assert ms.get(OP(), rec.memory_id).state is LifecycleState.EXPIRED


# ============================ B. schema v14 migration ============================


def test_fresh_db_is_v14_with_memory_tables(tmp_path):
    p = str(tmp_path / "fresh.db")
    CheckpointStore(p)
    assert meta_version(p) == str(SCHEMA_VERSION) == "16"
    tabs = tables(p)
    assert {"memories", "memory_revisions", "memory_audit"} <= tabs


def test_v13_fixture_migrates_and_preserves_everything(tmp_path):
    p = make_v13_fixture(tmp_path)
    assert meta_version(p) == "13"
    assert "memories" not in tables(p)
    size_before = os.path.getsize(p)
    CheckpointStore(p)  # migrates 13 -> 14 atomically
    assert meta_version(p) == "16"
    assert {"memories", "memory_revisions", "memory_audit"} <= tables(p)
    conn = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
    try:
        assert conn.execute("SELECT COUNT(*) FROM runs WHERE run_id='run_legacy1'"
                            ).fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM sources").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM approvals").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM tool_executions").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM quota_reservations").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM api_reservations").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM meta WHERE key LIKE 'apitoken:%'"
                            ).fetchone()[0] == 1
    finally:
        conn.close()
    assert os.path.getsize(p) >= size_before  # additive only, nothing dropped


def test_migration_is_idempotent(tmp_path):
    p = make_v13_fixture(tmp_path)
    CheckpointStore(p)
    v1 = meta_version(p)
    CheckpointStore(p)  # reopen: no-op
    CheckpointStore(p)
    assert meta_version(p) == v1 == "16"


def test_interrupted_migration_rolls_back_and_retries(tmp_path, monkeypatch):
    p = make_v13_fixture(tmp_path)

    def boom(self):
        _exec = checkpoints._exec_schema(self._conn, checkpoints._MEMORY_SCHEMA)
        raise RuntimeError("simulated crash mid-migration")

    monkeypatch.setattr(CheckpointStore, "_migrate_13_to_14", boom)
    with pytest.raises(RuntimeError, match="simulated crash"):
        CheckpointStore(p)
    # full rollback: still v13, memory tables absent, v13 data intact
    assert meta_version(p) == "13"
    assert "memories" not in tables(p)
    conn = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
    try:
        assert conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0] == 1
    finally:
        conn.close()
    monkeypatch.undo()
    cp = CheckpointStore(p)  # retry succeeds
    assert meta_version(p) == "16"
    assert cp._conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0] == 1


def test_concurrent_initialization_two_connections(tmp_path):
    p = make_v13_fixture(tmp_path)
    results: list[str] = []
    barrier = threading.Barrier(2)

    def opener():
        barrier.wait()
        try:
            CheckpointStore(p)
            results.append("ok")
        except Exception as e:
            results.append(f"err:{e}")

    threads = [threading.Thread(target=opener) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    assert results == ["ok", "ok"], results
    assert meta_version(p) == "16"


def test_future_schema_rejected_and_v090_cannot_open_v15(tmp_path, monkeypatch):
    p = str(tmp_path / "f.db")
    CheckpointStore(p)
    assert meta_version(p) == "16"
    conn = sqlite3.connect(p)
    conn.execute("UPDATE meta SET value='999' WHERE key='schema_version'")
    conn.commit()
    conn.close()
    with pytest.raises(Exception, match="refusing"):
        CheckpointStore(p)
    # simulate a v0.9.0 runtime (SCHEMA_VERSION=13): it accepts v13, refuses v15
    monkeypatch.setattr(checkpoints, "SCHEMA_VERSION", 13)
    v13 = make_v13_fixture(tmp_path, "v13.db")
    CheckpointStore(v13)  # v0.9.0 semantics: opens v13 fine
    with pytest.raises(Exception, match="refusing"):
        CheckpointStore(p)  # ...but refuses the v15 database


def test_historical_migration_chain_still_works(tmp_path):
    # v3 fixture migrates through the whole chain to v14 (existing paths intact)
    p = str(tmp_path / "old.db")
    cp = CheckpointStore(p)
    conn = cp._conn
    conn.execute("UPDATE meta SET value='3' WHERE key='schema_version'")
    conn.commit()
    conn.close()
    CheckpointStore(p)
    assert meta_version(p) == "16"
    assert "memories" in tables(p)


# ============================ C. backup and recovery ==============================


def test_backup_consistent_integrity_and_permissions(tmp_path):
    p = make_v13_fixture(tmp_path)
    bdir = tmp_path / "backups"
    res = backup_database(p, bdir)
    assert res.integrity_ok and res.path.exists() and res.bytes > 0
    assert verify_backup(res.path)
    # snapshot is a consistent v13 copy (pre-migration state preserved)
    assert meta_version(str(res.path)) == "13"
    conn = sqlite3.connect(f"file:{res.path}?mode=ro", uri=True)
    try:
        assert conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0] == 1
    finally:
        conn.close()
    if os.name == "posix":
        assert (os.stat(res.path).st_mode & 0o777) == 0o600
        assert (os.stat(bdir).st_mode & 0o777) == 0o700


def test_backup_no_silent_overwrite_and_bounded_pruning(tmp_path):
    p = str(tmp_path / "x.db")
    CheckpointStore(p)
    bdir = tmp_path / "b"
    import geosgan_hive.memory.backup as bmod
    # deterministic: fixed stamp AND fixed random suffix for BOTH calls ->
    # identical generated name
    real_strftime = bmod.time.strftime
    real_hex = bmod.secrets.token_hex
    bmod.time.strftime = lambda fmt, tt: "20260101T000000"
    bmod.secrets.token_hex = lambda n: "aaaa"
    try:
        r1 = backup_database(p, bdir, label="same")
        with pytest.raises(BackupError, match="no overwrite"):
            backup_database(p, bdir, label="same")  # same stamp+pid+hex+label -> same name
    finally:
        bmod.time.strftime = real_strftime
        bmod.secrets.token_hex = real_hex
    # bounded pruning: 3 backups with max_backups=2 prunes the oldest AND reports it
    r2 = backup_database(p, bdir, label="b2")
    time.sleep(0.01)
    r3 = backup_database(p, bdir, label="b3")  # unbounded so far: 3 backups
    assert len(list(bdir.glob("geosgan-hive-backup-*.db"))) == 3
    # deterministic mtimes, then a bounded call prunes the oldest AND reports it
    for i, r in enumerate((r1, r2, r3)):
        os.utime(r.path, (1000 + i, 1000 + i))
    r4 = backup_database(p, bdir, label="b4", max_backups=2)
    assert r1.path in r4.pruned  # reported, not silent
    remaining = list(bdir.glob("geosgan-hive-backup-*.db"))
    assert len(remaining) == 2 and r4.path in [x for x in remaining]


def test_backup_fails_closed_on_missing_source_and_low_disk(tmp_path, monkeypatch):
    with pytest.raises(BackupError, match="does not exist"):
        backup_database(tmp_path / "nope.db", tmp_path / "b")
    p = str(tmp_path / "x.db")
    CheckpointStore(p)
    import geosgan_hive.memory.backup as bmod

    class _TinyFree:
        free = 1  # byte

    monkeypatch.setattr(bmod.shutil, "disk_usage", lambda p: _TinyFree())
    with pytest.raises(BackupError, match="insufficient disk"):
        backup_database(p, tmp_path / "b2")
    b2 = tmp_path / "b2"
    assert not b2.exists() or not list(b2.glob("*.db"))  # no partial backup left


def test_corrupted_backup_fails_verification_and_restore(tmp_path):
    p = str(tmp_path / "x.db")
    CheckpointStore(p)
    backup_database(p, tmp_path / "b")
    bad = tmp_path / "bad.db"
    bad.write_bytes(b"not a database at all" * 100)
    assert not verify_backup(bad)
    with pytest.raises(BackupError, match="verification"):
        restore_database(bad, tmp_path / "out.db")
    with pytest.raises(BackupError, match="verification"):
        restore_database(tmp_path / "missing.db", tmp_path / "out.db")


def test_restore_v13_backup_in_compatible_runtime(tmp_path, monkeypatch):
    p = make_v13_fixture(tmp_path)
    res = backup_database(p, tmp_path / "b")  # pre-migration v13 snapshot
    dest = tmp_path / "restored.db"
    out = restore_database(res.path, dest)
    assert out == dest and verify_backup(dest)
    assert meta_version(str(dest)) == "13"  # still v13: openable by v0.9.0
    monkeypatch.setattr(checkpoints, "SCHEMA_VERSION", 13)
    CheckpointStore(str(dest))  # v0.9.0-semantics runtime opens the restored v13 file
    monkeypatch.undo()
    with pytest.raises(BackupError, match="no silent overwrite"):
        restore_database(res.path, dest)
    # and THIS runtime migrates the restored file forward with data intact
    cp = CheckpointStore(str(dest))
    assert meta_version(str(dest)) == "16"
    assert cp._conn.execute("SELECT COUNT(*) FROM sources").fetchone()[0] == 1


def test_pre_migration_backup_dir_option(tmp_path):
    p = make_v13_fixture(tmp_path)
    bdir = tmp_path / "pre"
    CheckpointStore(p, pre_migration_backup_dir=str(bdir))
    backups = list(bdir.glob("geosgan-hive-backup-*.db"))
    assert len(backups) == 1
    assert meta_version(str(backups[0])) == "13"  # snapshot taken BEFORE migration
    assert meta_version(p) == "16"


# ============================ D/E. durable repository =============================


def test_create_get_roundtrip_and_ownership_binding(tmp_path):
    cp, ms, _ = make_pair(tmp_path)
    rec = ms.create(ALICE(), {"memory_type": "semantic", "content": "sky is blue",
                              "project_id": "global"})
    assert rec.owner == "user:alice"  # bound to context principal, not caller data
    got = ms.get(ALICE(), rec.memory_id)
    assert got is not None and got.content == "sky is blue" and got.revision == 1
    # ledger-style audit row written in the same txn
    row = cp._conn.execute(
        "SELECT op, actor, outcome, reason_code FROM memory_audit ORDER BY seq"
    ).fetchall()
    assert any(r["op"] == "create" and r["outcome"] == "allowed" and r["actor"] == "user:alice"
               for r in row)


def test_forged_ownership_and_trusted_fields_rejected(tmp_path):
    cp, ms, _ = make_pair(tmp_path)
    with pytest.raises(MemoryValidationError):
        ms.create(ALICE(), {"memory_type": "semantic", "content": "x",
                            "owner": "operator:root"})  # unknown field
    with pytest.raises(MemoryValidationError):
        ms.create(ALICE(), {"memory_type": "semantic", "content": "x",
                            "trust": "operator_approved"})
    with pytest.raises(MemoryDeniedError):
        ms.create(AGENT(), {"memory_type": "semantic", "content": "agent note"})
    # nothing persisted
    assert cp._conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0] == 0


def test_cross_identity_and_cross_project_denied(tmp_path):
    cp, ms, _ = make_pair(tmp_path)
    rec = ms.create(ALICE(), {"memory_type": "semantic", "content": "c",
                              "project_id": "proj_abcd1234"},
                    ) if False else None
    # alice cannot create in a project without membership (no oracle)
    with pytest.raises(MemoryDeniedError):
        ms.create(ALICE(), {"memory_type": "semantic", "content": "c",
                            "project_id": "proj_abcd1234"})
    member = ctx("user", "alice", project_role_fn=lambda pid, pr: "member")
    rec = ms.create(member, {"memory_type": "semantic", "content": "proj note",
                              "project_id": "proj_abcd1234"})
    assert ms.get(BOB(), rec.memory_id) is None  # cross-identity: not returned
    with pytest.raises(MemoryDeniedError):
        ms.update(BOB(), rec.memory_id, {"memory_type": "semantic", "content": "x",
                                         "project_id": "proj_abcd1234"},
                  expected_revision=1)
    # global listing never leaks the other project's records
    assert ms.list(ALICE()) == []
    proj_list = ms.list(member, project_id="proj_abcd1234")
    assert [r.memory_id for r in proj_list] == [rec.memory_id]


def test_agent_read_in_run_scope_but_never_write(tmp_path):
    cp, ms, _ = make_pair(tmp_path)
    rec = ms.create(ALICE(), {"memory_type": "semantic", "content": "shared fact"})
    assert ms.get(AGENT(), rec.memory_id).content == "shared fact"
    out_of_scope = ctx("agent", "a1")  # no run_id
    assert ms.get(out_of_scope, rec.memory_id) is None
    with pytest.raises(MemoryDeniedError):
        ms.create(AGENT(), {"memory_type": "semantic", "content": "agent commit"})
    with pytest.raises(MemoryDeniedError):
        ms.update(AGENT(), rec.memory_id,
                  {"memory_type": "semantic", "content": "agent edit"}, expected_revision=1)


def test_sql_injection_in_identifiers_is_parameterized(tmp_path):
    cp, ms, _ = make_pair(tmp_path)
    ms.create(ALICE(), {"memory_type": "semantic", "content": "x"})
    assert ms.get(ALICE(), "x' OR '1'='1") is None
    assert ms.list(ALICE(), project_id="x' OR '1'='1 --") == []
    assert len(ms.list(ALICE())) == 1  # nothing leaked


def test_update_optimistic_concurrency_one_winner(tmp_path):
    cp, ms, p = make_pair(tmp_path)
    rec = ms.create(ALICE(), {"memory_type": "semantic", "content": "v1"})
    # two INDEPENDENT connections to the same file race the same revision
    ms2 = MemoryStore(p, enabled=True, clock=lambda: NOW)
    results = []

    def worker(store):
        try:
            store.update(ALICE(), rec.memory_id,
                         {"memory_type": "semantic", "content": "v2"},
                         expected_revision=1)
            results.append("win")
        except MemoryConflictError:
            results.append("conflict")

    t1 = threading.Thread(target=worker, args=(ms,))
    t2 = threading.Thread(target=worker, args=(ms2,))
    t1.start()
    t2.start()
    t1.join()
    t2.join()
    assert sorted(results) == ["conflict", "win"]
    final = ms.get(ALICE(), rec.memory_id)
    assert final.revision == 2 and final.content == "v2"
    # no partial writes: exactly one revision-2 row
    assert cp._conn.execute(
        "SELECT COUNT(*) FROM memory_revisions WHERE memory_id=? AND revision=2",
        (rec.memory_id,)).fetchone()[0] == 1


def test_cross_process_concurrent_update_single_winner(tmp_path):
    cp, ms, p = make_pair(tmp_path)
    rec = ms.create(ALICE(), {"memory_type": "semantic", "content": "v1"})
    code = (
        "import sys\n"
        "from geosgan_hive.memory import MemoryActorContext, Principal\n"
        "from geosgan_hive.memory.store import MemoryStore, MemoryConflictError\n"
        "ms = MemoryStore(sys.argv[1], enabled=True)\n"
        "c = MemoryActorContext.for_principal(Principal(kind='user', name='alice'))\n"
        "try:\n"
        "    ms.update(c, sys.argv[2], {'memory_type': 'semantic', 'content': 'v2'},"
        " expected_revision=1)\n"
        "    print('win')\n"
        "except MemoryConflictError:\n"
        "    print('conflict')\n"
    )
    procs = [subprocess.run([sys.executable, "-c", code, p, rec.memory_id],
                            capture_output=True, text=True) for _ in range(2)]
    outs = sorted(pr.stdout.strip() for pr in procs)
    assert outs == ["conflict", "win"], (outs, [pr.stderr[-200:] for pr in procs])
    assert ms.get(ALICE(), rec.memory_id).revision == 2


def test_digest_mismatch_fails_closed(tmp_path):
    cp, ms, _ = make_pair(tmp_path)
    rec = ms.create(ALICE(), {"memory_type": "semantic", "content": "original"})
    cp._conn.execute("UPDATE memories SET content='tampered' WHERE memory_id=?",
                     (rec.memory_id,))
    cp._conn.commit()
    with pytest.raises(MemoryCorruptionError):
        ms.get(ALICE(), rec.memory_id)
    # corruption audit persisted (separate txn after rollback)
    row = cp._conn.execute(
        "SELECT reason_code, outcome FROM memory_audit WHERE reason_code='corruption_fail_closed'"
    ).fetchone()
    assert row is not None and row["outcome"] == "denied"


def test_lifecycle_semantics_and_retrieval_denial(tmp_path):
    cp, ms, _ = make_pair(tmp_path)
    rec = ms.create(ALICE(), {"memory_type": "semantic", "content": "keep me"})
    ms.transition(ALICE(), rec.memory_id, LifecycleState.ARCHIVED, expected_revision=1)
    assert ms.get(ALICE(), rec.memory_id) is None          # archived: not retrievable
    assert ms.get(OP(), rec.memory_id).state is LifecycleState.ARCHIVED
    assert ms.list(ALICE()) == []
    ms.transition(OP(), rec.memory_id, LifecycleState.DELETED, expected_revision=2)
    assert ms.get(OP(), rec.memory_id) is None
    assert cp._conn.execute("SELECT COUNT(*) FROM memories WHERE memory_id=?",
                            (rec.memory_id,)).fetchone()[0] == 0
    assert cp._conn.execute(
        "SELECT COUNT(*) FROM memory_revisions WHERE memory_id=?",
        (rec.memory_id,)).fetchone()[0] == 0  # cascade purged history


def test_forget_purges_raw_content_revisions_and_index(tmp_path):
    cp, ms, _ = make_pair(tmp_path)
    rec = ms.create(ALICE(), {"memory_type": "semantic", "content": "sensitive-ish text"})
    ms.update(ALICE(), rec.memory_id, {"memory_type": "semantic",
                                       "content": "sensitive-ish text v2",
                                       "provenance": {"note": "private metadata"}},
              expected_revision=1)
    ms.transition(ALICE(), rec.memory_id, LifecycleState.FORGOTTEN, expected_revision=2)
    tomb = ms.get(OP(), rec.memory_id)
    assert tomb.state is LifecycleState.FORGOTTEN and tomb.content is None
    assert tomb.provenance_json == "{}"
    assert tomb.source_ref is None
    assert cp._conn.execute("SELECT COUNT(*) FROM memory_revisions WHERE memory_id=?",
                            (rec.memory_id,)).fetchone()[0] == 0
    if ms.fts_enabled:
        assert cp._conn.execute("SELECT COUNT(*) FROM memories_fts WHERE memory_id=?",
                                (rec.memory_id,)).fetchone()[0] == 0
    assert ms.get(ALICE(), rec.memory_id) is None


def test_invalid_transition_and_revision_conflict(tmp_path):
    cp, ms, _ = make_pair(tmp_path)
    rec = ms.create(ALICE(), {"memory_type": "semantic", "content": "x"})
    with pytest.raises(MemoryConflictError):  # wrong expected revision
        ms.transition(ALICE(), rec.memory_id, LifecycleState.FORGOTTEN, expected_revision=9)
    ms.transition(ALICE(), rec.memory_id, LifecycleState.FORGOTTEN, expected_revision=1)
    with pytest.raises(MemoryValidationError):  # a forgotten record cannot be archived
        ms.transition(ALICE(), rec.memory_id, LifecycleState.ARCHIVED, expected_revision=2)
    assert ms.transition(ALICE(), rec.memory_id, LifecycleState.DELETED,
                         expected_revision=2) is None
    assert ms.get(OP(), rec.memory_id) is None


def test_expired_sweep_bounded_and_audited(tmp_path):
    now = [NOW]
    limits = MemoryLimits(sweep_batch=2)
    cp, ms, _ = make_pair(tmp_path, clock=lambda: now[0], limits=limits)
    ids = [ms.create(ALICE(), {"memory_type": "episodic", "content": f"e{i}",
                               "retention": "expiring", "expires_in_seconds": 10}).memory_id
           for i in range(3)]
    now[0] = NOW + timedelta(seconds= 100)
    assert ms.sweep_expired(OP()) == 2          # bounded by sweep_batch
    assert ms.sweep_expired(OP()) == 1
    assert all(ms.get(ALICE(), i) is None for i in ids)
    assert all(ms.get(OP(), i).state is LifecycleState.EXPIRED for i in ids)
    n = cp._conn.execute(
        "SELECT COUNT(*) FROM memory_audit WHERE reason_code='expired'").fetchone()[0]
    assert n == 3



def test_future_records_do_not_starve_expiration_sweep(tmp_path):
    now = [NOW]
    _, store, _ = make_pair(tmp_path, clock=lambda: now[0],
                            limits=MemoryLimits(sweep_batch=1))
    future = store.create(ALICE(), {"memory_type": "semantic", "content": "future",
                                   "retention": "expiring", "expires_in_seconds": 600})
    due = store.create(ALICE(), {"memory_type": "semantic", "content": "due",
                                "retention": "expiring", "expires_in_seconds": 10})
    now[0] += timedelta(seconds=30)
    with pytest.raises(MemoryValidationError, match="positive integer"):
        store.sweep_expired(OP(), batch=-1)
    assert store.sweep_expired(OP()) == 1
    assert store.get(OP(), due.memory_id).state is LifecycleState.EXPIRED
    assert store.get(OP(), future.memory_id).state is LifecycleState.ACTIVE


def test_quota_limits_atomic_and_explicit(tmp_path):
    limits = MemoryLimits(max_records_per_owner=2, max_records_global=3,
                          max_audit_rows=5, max_revisions_per_memory=2, max_list=1)
    cp, ms, _ = make_pair(tmp_path, limits=limits)
    ms.create(ALICE(), {"memory_type": "semantic", "content": "a"})
    ms.create(ALICE(), {"memory_type": "semantic", "content": "b"})
    with pytest.raises(MemoryQuotaError, match="per-owner"):
        ms.create(ALICE(), {"memory_type": "semantic", "content": "c"})
    # no silent eviction: the first two are still there
    assert cp._conn.execute(
        "SELECT COUNT(*) FROM memories WHERE owner='user:alice'").fetchone()[0] == 2
    # audit growth bounded at 5 rows
    for i in range(10):
        try:
            ms.create(BOB(), {"memory_type": "semantic", "content": f"bob{i}"})
        except MemoryQuotaError:
            pass
    assert cp._conn.execute("SELECT COUNT(*) FROM memory_audit").fetchone()[0] <= 5
    # list limit clamped to max_list=1
    assert len(ms.list(ALICE(), limit=100)) == 1


def test_revision_history_capped(tmp_path):
    limits = MemoryLimits(max_revisions_per_memory=2)
    cp, ms, _ = make_pair(tmp_path, limits=limits)
    rec = ms.create(ALICE(), {"memory_type": "semantic", "content": "v1"})
    for i in range(2, 5):
        rec = ms.update(ALICE(), rec.memory_id, {"memory_type": "semantic",
                                                  "content": f"v{i}"},
                        expected_revision=i - 1)
    n = cp._conn.execute("SELECT COUNT(*) FROM memory_revisions WHERE memory_id=?",
                         (rec.memory_id,)).fetchone()[0]
    assert n == 2  # bounded; current revision always kept
    assert ms.get(ALICE(), rec.memory_id).revision == 4


def test_disabled_store_persists_nothing(tmp_path):
    cp, ms, _ = make_pair(tmp_path, enabled=False)
    for fn in (lambda: ms.create(ALICE(), {"memory_type": "semantic", "content": "x"}),
               lambda: ms.get(ALICE(), "mem_0000000000000000"),
               lambda: ms.list(ALICE()),
               lambda: ms.sweep_expired(OP())):
        with pytest.raises(MemoryDisabledError):
            fn()
    assert cp._conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0] == 0
    assert cp._conn.execute("SELECT COUNT(*) FROM memory_audit").fetchone()[0] == 0


def test_credential_shaped_content_refused(tmp_path):
    cp, ms, _ = make_pair(tmp_path)
    with pytest.raises(MemoryValidationError, match="credential"):
        ms.create(ALICE(), {"memory_type": "semantic",
                            "content": "key is sk-abcdefghijklmnopqrstuvwxyz123456 ok"})
    assert cp._conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0] == 0
    row = cp._conn.execute(
        "SELECT outcome, reason_code FROM memory_audit WHERE op='create'").fetchone()
    assert row["outcome"] == "validation_failed" and row["reason_code"] == "credential_refused"
    # honest limitation: short secrets below the regex threshold are NOT caught
    rec = ms.create(ALICE(), {"memory_type": "semantic", "content": "pw hunter2"})
    assert ms.get(ALICE(), rec.memory_id) is not None


def test_audit_rows_never_contain_raw_content_or_secrets(tmp_path):
    cp, ms, _ = make_pair(tmp_path)
    ms.create(ALICE(), {"memory_type": "semantic", "content": "plain content"})
    try:
        ms.create(ALICE(), {"memory_type": "semantic",
                            "content": "sk-abcdefghijklmnopqrstuvwxyz999999"})
    except MemoryValidationError:
        pass
    rows = cp._conn.execute("SELECT detail, reason_code FROM memory_audit").fetchall()
    for r in rows:
        assert "plain content" not in r["detail"]
        assert "sk-abcdefghijklmnopqrstuvwxyz999999" not in r["detail"]


# ============================ F. FTS5 foundation ===================================


def test_fts_index_maintained_transactionally(tmp_path):
    cp, ms, _ = make_pair(tmp_path)
    assert ms.fts_enabled
    rec = ms.create(ALICE(), {"memory_type": "semantic", "content": "alpha beta"})
    assert ms.index_consistency()["consistent"] == 1
    ms.update(ALICE(), rec.memory_id, {"memory_type": "semantic", "content": "gamma"},
              expected_revision=1)
    assert ms.index_consistency()["consistent"] == 1
    n = cp._conn.execute("SELECT COUNT(*) FROM memories_fts WHERE memory_id=?",
                         (rec.memory_id,)).fetchone()[0]
    assert n == 1  # no duplicate index rows after update
    ms.transition(ALICE(), rec.memory_id, LifecycleState.ARCHIVED, expected_revision=2)
    assert cp._conn.execute("SELECT COUNT(*) FROM memories_fts WHERE memory_id=?",
                            (rec.memory_id,)).fetchone()[0] == 0
    assert ms.index_consistency()["consistent"] == 1


def test_fts_unavailable_fallback_bounded(tmp_path, monkeypatch):
    monkeypatch.setattr(checkpoints, "_fts5_available", lambda: False)
    monkeypatch.setattr(checkpoints, "_FTS5_CACHE", False)
    p = str(tmp_path / "nofts.db")
    cp = CheckpointStore(p)
    assert "memories_fts" not in tables(p)  # no index created without FTS5
    ms = MemoryStore(store=cp, enabled=True, clock=lambda: NOW)
    assert not ms.fts_enabled
    rec = ms.create(ALICE(), {"memory_type": "semantic", "content": "no fts here"})
    assert ms.get(ALICE(), rec.memory_id).content == "no fts here"
    assert len(ms.list(ALICE())) == 1
    assert ms.index_consistency()["fts_indexed"] == -1
    with pytest.raises(MemoryDeniedError):  # rebuild is operator-only
        ms.rebuild_index(ALICE())
    with pytest.raises(MemoryError, match="FTS5 not enabled"):
        ms.rebuild_index(OP())


def test_indexed_db_opened_without_fts_still_enforces_authz(tmp_path, monkeypatch):
    cp, ms, p = make_pair(tmp_path)
    rec = ms.create(ALICE(), {"memory_type": "semantic", "content": "indexed"})
    # plant a stale/forged index row: it must never bypass authz or lifecycle
    cp._conn.execute("INSERT INTO memories_fts (content, memory_id) VALUES ('forged', ?)",
                     (rec.memory_id,))
    cp._conn.commit()
    monkeypatch.setattr(checkpoints, "_fts5_available", lambda: False)
    monkeypatch.setattr(checkpoints, "_FTS5_CACHE", False)
    ms2 = MemoryStore(p, enabled=True, clock=lambda: NOW)  # fallback mode
    assert not ms2.fts_enabled
    assert ms2.get(ALICE(), rec.memory_id).content == "indexed"  # base table governs
    assert ms2.get(BOB(), rec.memory_id) is None                 # authz still enforced
    ms2.transition(ALICE(), rec.memory_id, LifecycleState.FORGOTTEN, expected_revision=1)
    assert ms2.get(ALICE(), rec.memory_id) is None
    assert ms2.list(ALICE()) == []


def test_index_inconsistency_detected_and_rebuilt(tmp_path):
    cp, ms, _ = make_pair(tmp_path)
    rec = ms.create(ALICE(), {"memory_type": "semantic", "content": "x"})
    assert ms.index_consistency()["consistent"] == 1
    cp._conn.execute("DELETE FROM memories_fts WHERE memory_id=?", (rec.memory_id,))
    cp._conn.commit()
    assert ms.index_consistency()["consistent"] == 0
    with pytest.raises(MemoryDeniedError):  # non-operator cannot rebuild
        ms.rebuild_index(ALICE())
    assert ms.rebuild_index(OP()) == 1
    assert ms.index_consistency()["consistent"] == 1
    assert ms.index_consistency()["orphans"] == 0


def test_index_failure_rolls_back_the_whole_write(tmp_path):
    cp, ms, _ = make_pair(tmp_path)
    cp._conn.execute("DROP TABLE memories_fts")  # index vanishes under the store
    cp._conn.commit()
    with pytest.raises(sqlite3.Error):
        ms.create(ALICE(), {"memory_type": "semantic", "content": "x"})
    # atomic rollback: no partial write, no audit row for the failed create
    assert cp._conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0] == 0
    assert cp._conn.execute(
        "SELECT COUNT(*) FROM memory_audit WHERE reason_code='created'").fetchone()[0] == 0
