# GEOSGAN HIVE v0.10.0 — M2: Persistent Storage and Schema v14 Migration

Status: **implemented**. Baseline: `docs/persistent-memory-engine-m0.md` (§14
corrections) + M1 contracts/policy (`docs/persistent-memory-engine-m1.md`).

Everything is offline, pure stdlib + existing pydantic, no new dependencies,
no background workers, no model calls. Memory remains **disabled by default**
(`MemoryStore(enabled=False)` refuses every operation and persists nothing).

## A. M1 residual security review — findings and fixes

Reviewed the actual M1 implementation; failing-first tests in
`tests/test_memory_m2.py` §A.

| Finding | Fix |
|---|---|
| `TrustedMemoryRecord.model_validate_json` bypassed the `model_validate` mint guard (pydantic has a separate JSON path) — confirmed defect | `model_validate_json` override added; `model_validate` / `model_construct` / `model_copy` all refused outside the mint context; `trusted_record_from_fields()` is the only load path and verifies the digest FIRST (fail closed) |
| `MemoryActorContext` could theoretically be deserialized | `model_validate`/`model_validate_json`/`model_construct` all raise; sole constructor is `for_principal()`, which DERIVES role from the principal kind — no caller-supplied role |
| `mint_trusted_record` treated only kind `user` as user-like; a `client` principal could mint non-USER origins — confirmed defect | kinds `user`+`client` both restricted to USER origin |
| Audit free-text `detail` was the only explanation field | structured `reason_code` (`[a-z0-9_]{1,64}`) added and preferred; `detail` stays bounded (≤512B), redacted, optional |
| Mutable nested `provenance` on the frozen input could theoretically drift from the minted digest | mint serializes provenance to canonical JSON at mint time; test proves post-mint mutation of the input cannot invalidate the trusted record |

Honest boundary (documented, not claimed away): the mint/context guards stop
**accidental untrusted deserialization** (API JSON, model output). Arbitrary
**trusted** Python code can always bypass them — no constructor-level isolation
from trusted code is claimed. Expiration is evaluated ONLY against the store's
trusted injected clock (test with fake clock). Principal ids are canonical
`kind:name`, round-trip tested, token digests rejected.

## B. Schema v14 (additive, in `CheckpointStore`)

- `SCHEMA_VERSION = 14`; new tables `memories`, `memory_revisions`
  (FK `ON DELETE CASCADE`), `memory_audit`, indexes on owner/project/state/expiry;
  optional `memories_fts` FTS5 virtual table. All `CREATE ... IF NOT EXISTS`,
  parameterized SQL, CHECK constraints mirror the contract bounds (content
  ≤4000 UTF-8 bytes via `length(CAST(... AS BLOB))`, provenance ≤2048, audit
  detail ≤512, enums).
- Migration runs inside the existing single `BEGIN IMMEDIATE` transaction in
  `CheckpointStore.__init__` (`_migrate_13_to_14`, idempotent). Interrupted
  migration rolls back fully and retries on next open (crash-injection test).
  Concurrent initialization by two connections is serialized by
  `BEGIN IMMEDIATE` + `busy_timeout` (test). Historical v3→…→v13 chain intact
  (existing tests, now landing on 14). Future versions (`>14`) rejected;
  **v0.9.0 (SCHEMA_VERSION=13) refuses to open a v14 file** (tested by
  simulating the v0.9.0 constant — matches M0 correction A4).
- v13 fixture with runs/sources/approvals/ledger/quota/api-reservations/apitoken
  meta migrates with **all rows preserved** (test).
- Optional `pre_migration_backup_dir` on `CheckpointStore`: takes a Backup-API
  snapshot BEFORE any forward migration (fail closed before mutating).

## C. Backup and recovery (`memory/backup.py`)

- `sqlite3.Connection.backup()` only — never a raw copy of an active WAL file.
- Post-backup `PRAGMA integrity_check`; failure → partial file removed,
  `BackupError` (fail closed). Pre-flight disk-space check. Unique target
  names; existing target → error (no silent overwrite). POSIX permissions
  0o600 file / 0o700 dir (Windows best-effort, documented). Bounded retention:
  `max_backups` prunes oldest pattern-matching backups and RETURNS the pruned
  list (never silent; unrelated files never touched). Backups are NOT encrypted.
- `restore_database()` verifies the backup first, refuses overwrite, and
  integrity-checks the result. A restored pre-migration backup is still v13 —
  openable by a v0.9.0-semantics runtime (tested) and migrated forward by this
  runtime with data intact (tested, incl. in a subprocess).

## D/E. Durable repository (`memory/store.py`)

- `MemoryStore(path)` (own connection, cross-process safe) or
  `MemoryStore(store=CheckpointStore)` (shared connection + shared lock).
  Requires schema v14 (refuses v13 with instructions, refuses future).
- Ops: `create` / `get` / `update(expected_revision)` / `transition`
  (archive|forget|delete|expire) / `sweep_expired` / `list` / `stats` /
  `index_consistency` / `rebuild_index`. **Every op is one atomic
  `BEGIN IMMEDIATE` transaction** containing record + revision + FTS + audit.
- Authorization always via `MemoryPolicy` + trusted `MemoryActorContext`;
  ownership bound at mint (`owner=ctx.principal.id`); agents can never write;
  unauthorized `get`/`list` return `None`/`[]` without leaking existence
  (audit DENIED rows recorded). SQL is parameterized everywhere (injection
  test).
- Every load recomputes the canonical sha256 digest → `MemoryCorruptionError`
  fail-closed, record never returned, corruption audited in a separate txn.
- Optimistic concurrency: exact `expected_revision`; one winner, explicit
  `MemoryConflictError` for losers; tested with 2 independent connections in
  threads AND 2 OS processes — exactly one `win`.
- Expiration evaluated against the trusted clock only; lazy expiry on read
  (same txn), bounded explicit `sweep_expired` (batch-limited, no background
  sweeper).

## F. FTS5 foundation

- Capability probed against a throwaway in-memory DB (`_fts5_available`,
  cached, monkeypatchable); index table created only when available; runtime
  capability recorded in `meta.memory_fts5`.
- Index maintained in the same transaction as record writes (insert/update/
  archive/forget/delete all covered). Index failure rolls back the whole write
  (test: dropped index table → create raises, zero rows persisted).
- Fallbacks tested: fresh DB without FTS5 (no index, store fully works);
  indexed DB opened without FTS5 (fallback; planted forged/stale index rows
  can NEVER bypass authz or lifecycle — those are enforced on the base table,
  never on the index). `index_consistency()` detects drift; `rebuild_index()`
  repairs in bounded batches. No caller-supplied MATCH/raw SQL exists.
- Full retrieval/ranking remains M3.

## G. Retention, limits, deletion semantics (`MemoryLimits`)

Enforced atomically inside the write txn: global/per-owner record counts,
per-owner/per-project byte limits (UTF-8 bytes), revision-history cap,
audit-row cap, list clamp, sweep batch. Limit reached → explicit
`MemoryQuotaError`; **never silently evicts an active memory** (test).

Lifecycle semantics (tested):
- **archive**: state=archived, content kept, removed from index, not retrievable.
- **forget**: state=forgotten tombstone, content NULLed, revision rows and
  index row purged (raw content not retained), not retrievable.
- **delete**: row removed (revisions cascade), index purged, audit keeps only
  id+digest.
- **expire**: state=expired, content kept, removed from index, not retrievable;
  enforced by sweep/lazy expiry against the trusted clock.

Documented limitations: deleted bytes may persist in SQLite WAL frames,
snapshots, backups, logs and previously exported copies until compaction —
**no secure-erasure claim** (M0 §E). Plaintext local storage.

## H. Storage security

All local. DB/WAL/SHM hardened to 0o600 by existing `_harden_permissions`
(POSIX; Windows best-effort, documented). Backup files 0o600. No external
sync/telemetry/cloud. Audit rows are bounded structured metadata (fixed
columns, redacted ≤512B detail, reason codes); raw content/credentials never
stored (structural + credential-shape refusal on create/update; honest test
that sub-threshold secrets are NOT caught — regex is a mitigation).

## I. Resource measurements (sandbox: CPython 3.12.14, Linux x86-64, stdlib
SQLite with FTS5, WAL; synthetic data; single process unless noted)

| Metric | Result |
|---|---|
| Migration db size (empty v13 → v14) | 233,472 → 233,472 B (delta 0) |
| 100 / 1,000 / 10,000 records | db 368,640 B / 1,724,416 B / 14,987,264 B; content 22.0k / 220.9k / 2,218,890 B; insert 0.36s / 3.27s / 76.7s (avg 3.6 / 3.3 / 7.7 ms, WAL fsync bound) |
| 1,000 updates | 3.18 s (avg 3.18 ms), revision history capped at 5 |
| FTS index maintenance | 1.22× insert cost (3.60s vs 2.95s per 1,000) |
| Peak RSS during 5,000 inserts | +0.5 MB over baseline 68.4 MB |
| Idle CPU (2 s window) | 0.000 s — no background workers |
| Concurrent writes | 100 writes from 4 independent connections in 0.40 s, all stored, 0 errors |
| Sweep | 2,000 expired records in 4.59 s (batch 500) |

Bounds in tests are deliberately generous (anti-flaky). No hardware minimums
claimed; FakeLLM not involved; nothing extrapolated to real inference.

## J. Verification

- `tests/test_memory_m2.py`: 41 tests · `tests/test_memory_m2_perf.py`: 7
  benchmark tests · M1 suite still 47. Full suite/CI counts in the delivery
  report.
- Migration, backup/restore, concurrency, corruption, FTS fallback, quota,
  lifecycle, credential refusal, disabled-mode — all covered by adversarial
  tests listed above.

## Remaining limitations / not in M2

No ranked retrieval (M3), no schema changes beyond additive v14, no agent/API
integration, no consent-bound sensitive writes, no encrypted backups, no
secure erasure, no signed exports, no GUI, no version bump, no PR.
`ZERO_COST_RELEASE_LOCAL_PROVIDERS = ("ollama",)` unchanged; zero paid API
consumption, zero model calls, zero live external requests in M2.
