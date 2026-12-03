# GEOSGAN HIVE v0.10.0 — M4: Persistent Conversations and Projects

Status: **contracts + pure policies + M3 residual fixes implemented in M4;
schema v15 was PROPOSED in M4 and IMPLEMENTED in M4B** (explicitly authorized).
See `docs/persistent-memory-engine-m4b.md` for the implemented design and the
§B corrections below. No persistence shipped in M4 itself: v14 memory tables
were not overloaded, and `meta` did not hold conversation histories.

## A. M3 residual review — confirmed defects fixed (failing-first)

| Area | Defect / gap found | Fix |
|---|---|---|
| A1 | `source_ref` check was existence-only — a valid id could reference another owner's run-scoped source | `_source_accessible`: must be unexpired (trusted clock) AND (team-visible OR run owned by the principal via the **durable `runs.owner`** — M4B-A1 corrected the initial `runs.lease_owner` binding, since the lease is temporary and changes on takeover); cross-owner refused (test) |
| A1 | agent/supervisor `any_owner` global retrieval could read ANY user's global memory in a run | retrieval now bound to the run's authorized `project_id` on the trusted context; no project → own records only; operator unchanged. Membership revalidated inside the read txn (revocation test) |
| A1 | nested deserialization could forge contexts/scopes | `__init__`/`model_validate`/`model_validate_json`/`model_construct` all refuse untrusted construction of `MemoryActorContext`/`RetrievalScope`/`TrustedMemoryRecord` (pydantic `Model(**data)` bypass found and closed) |
| A2 | forged FTS row could make an unrelated authorized record a *candidate* (content was safe, candidacy was not) | search now compares `f.content` to base `m.content` and drops mismatches (`corrupt_skipped`), dedupes duplicate index rows by memory_id |
| A2 | tokenizer changes only applied to new indexes | tokenizer pinned in `meta.memory_fts_tokenizer`; `index_consistency` reports `tokenizer_ok`; operator rebuild DROPs+recreates the index with the pinned tokenizer when mismatched |
| A2 | capability change tested only in-process | cross-process test (child with FTS5 off mutates, parent detects orphan and repairs before retrieval) |
| A3 | 1 char ≈ 1 token claimed too strong (emoji = multi-token) | `conservative_tokens` is now UTF-8 **byte**-based (bytes ≥ tokens), documented as conservative-not-universal; header/footer/meta lines counted in the same budget |
| A3 | `\u2028`/`\u2029` line separators could visually forge marker lines | context lines prefixed on `splitlines()` (all unicode line boundaries) |
| A4 | quota counters could drift after crash/tamper, silently | `verify_counters()` recomputes from base table; operator-only `repair_counters()` in one atomic txn |
| A4 | backup path substitution between O_EXCL and SQLite open | inode recorded at reservation; mismatch after backup → fail closed, partial removed |
| A4 | deadline only covered SQLite execution | documented: lock waits and Python ranking are bounded by candidate cap (≤2000) and limits; SQL deadline via progress handler |

## B. Schema gate — v15 is REQUIRED (proposal only, NOT implemented)

Schema v14 (memories/memory_revisions/memory_audit/fts) is **insufficient** for
persistent projects/conversations: memory tables have memory-specific CHECKs
and semantics (overloading them is forbidden), and `meta` must not hold
histories. Proposed **additive v14 → v15** (same pattern as v13→v14: one
`BEGIN IMMEDIATE` transaction, idempotent `IF NOT EXISTS`, parameterized DDL,
atomic rollback on interruption, pre-migration Backup-API snapshot via
`pre_migration_backup_dir`, v0.10-M4 clients refuse `schema_version > 15`):

```sql
CREATE TABLE projects (
  project_id TEXT PRIMARY KEY,            -- proj_<hex>
  owner TEXT NOT NULL,                    -- stable principal id
  status TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active','archived')),
  title TEXT NOT NULL CHECK (length(CAST(title AS BLOB)) <= 200),
  description TEXT NOT NULL DEFAULT '' CHECK (length(CAST(description AS BLOB)) <= 4000),
  settings_json TEXT NOT NULL DEFAULT '{}',
  revision INTEGER NOT NULL DEFAULT 1 CHECK (revision >= 1),
  created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
  integrity_sha256 TEXT NOT NULL
);
CREATE INDEX idx_projects_owner ON projects(owner);
CREATE TABLE project_members (
  project_id TEXT NOT NULL REFERENCES projects(project_id) ON DELETE CASCADE,
  principal_id TEXT NOT NULL,
  role TEXT NOT NULL CHECK (role IN ('owner','member','viewer')),
  granted_by TEXT NOT NULL, granted_at TEXT NOT NULL,
  PRIMARY KEY (project_id, principal_id)
);
CREATE TABLE conversations (
  conversation_id TEXT PRIMARY KEY,       -- conv_<hex>
  owner TEXT NOT NULL,
  project_id TEXT REFERENCES projects(project_id) ON DELETE SET NULL,
  status TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active','archived')),
  title TEXT NOT NULL CHECK (length(CAST(title AS BLOB)) <= 200),
  settings_json TEXT NOT NULL DEFAULT '{}',
  revision INTEGER NOT NULL DEFAULT 1,
  created_at TEXT NOT NULL, updated_at TEXT NOT NULL
);
CREATE INDEX idx_conv_owner ON conversations(owner);
CREATE INDEX idx_conv_project ON conversations(project_id);
CREATE TABLE conversation_messages (
  message_id TEXT PRIMARY KEY,            -- msg_<hex>
  conversation_id TEXT NOT NULL REFERENCES conversations(conversation_id) ON DELETE CASCADE,
  seq INTEGER NOT NULL,                   -- stable per-conversation ordering
  role TEXT NOT NULL CHECK (role IN ('user','assistant','system','tool')),
  author TEXT NOT NULL,                   -- principal id
  content TEXT NOT NULL CHECK (length(CAST(content AS BLOB)) <= 16000),
  run_id TEXT,
  source_refs_json TEXT NOT NULL DEFAULT '[]',
  artifact_refs_json TEXT NOT NULL DEFAULT '[]',
  status TEXT NOT NULL DEFAULT 'complete' CHECK (status IN ('complete','incomplete','failed')),
  created_at TEXT NOT NULL,
  UNIQUE (conversation_id, seq)          -- duplicate ids / ordering conflicts impossible
);
CREATE INDEX idx_msgs_conv ON conversation_messages(conversation_id, seq);
CREATE TABLE conversation_audit (
  seq INTEGER PRIMARY KEY AUTOINCREMENT,
  conversation_id TEXT, op TEXT NOT NULL, actor TEXT NOT NULL,
  outcome TEXT NOT NULL CHECK (outcome IN ('allowed','denied','validation_failed')),
  reason_code TEXT NOT NULL DEFAULT 'unspecified',
  detail TEXT NOT NULL DEFAULT '' CHECK (length(CAST(detail AS BLOB)) <= 512),
  at TEXT NOT NULL
);
```

Migration requirements: atomic single transaction; idempotent; all v14 data
preserved; interrupted migration rolls back and retries; concurrent init
serialized by `BEGIN IMMEDIATE`; rollback = drop new tables (safe only before
data exists — requires a pre-migration Backup-API snapshot); tests: realistic
v14 fixture, crash injection, cross-process concurrency, v14-open refusal by
older clients. **Authorized and implemented in M4B — see corrections below.**

### B-corrections applied in M4B (supersede the proposal above)

1. `conversations.project_id` uses **`ON DELETE RESTRICT`**, NOT
   `ON DELETE SET NULL` — project deletion must never silently widen
   conversation visibility or change ownership scope. Destructive project
   deletion is **not implemented in M4B** (deferred to M7); archive is the
   only terminal state.
2. `integrity_sha256` is persisted for **projects, conversations AND messages**
   (the proposal above omitted it on conversations); all loads verify the
   canonical digest and fail closed.
3. Bounded settings/refs enforced by CHECK on byte length
   (`settings_json` ≤ 4096 B, `source_refs_json`/`artifact_refs_json` ≤ 2048 B,
   `content` ≤ 16000 B); positive `seq`/`revision` CHECKs.
4. `UNIQUE (conversation_id, seq)` AND `UNIQUE (conversation_id, idempotency_key)`
   — atomic seq allocation plus duplicate-submission collapse.
5. Owner membership is unique and consistent with project ownership (created
   with the project; can never be removed or re-granted).
6. Members/viewers cannot grant themselves elevated roles; the `owner` role
   can never be granted via membership management (no ownership transfer in
   M4B).
7. `run_id`/`source_refs`/`artifact_refs` on messages are provenance pointers
   with **no FK** — validated in the repository against trusted
   ownership/scope (`runs.owner`, never the temporary `lease_owner`); never
   cascade into memories/sources/artifacts/runs.
8. `runs.owner` (durable run owner) is added in v15; `lease_owner` remains a
   temporary execution lease and is never data ownership.
9. Compatibility: **v14 runtimes REJECT schema v15** (the `v > SCHEMA_VERSION`
   guard — verified by test); v15 is additive so v14 data is preserved.
10. Existing **non-empty** databases require a **verified consistent
    pre-migration backup** (SQLite Backup API, taken while holding the
    BEGIN IMMEDIATE write lock); fresh empty databases need none. Backup
    failure fails closed — the migration does not proceed. No automatic
    backup deletion without explicit operator policy (`max_backups=None` =
    keep all).

## C/D/E/G/H/I. Contracts implemented (pure, no storage)

- `memory/projects.py`: `ProjectRecordInput` (untrusted, no owner/status/id
  fields), `mint_project` → `ProjectRecord` (stable owner, digest), `ProjectRole`
  (owner/member/viewer), `ProjectStatus`, `ProjectSettings`, `ProjectMembership`,
  `ProjectLimits`, and pure deny-by-default `ProjectPolicy` (oracle-based
  membership, fail-closed; ids are not credentials).
- `memory/conversations.py`: `ConversationRecordInput`, `ConversationRecord`,
  `ConversationMessageInput` (**no `role` field — untrusted input is always a
  user message**), `mint_message` (runtime roles only from agent/supervisor/
  operator authors; user messages only from user/client), `TrustedConversationMessage`
  (seq ordering, run/source/artifact refs, status incl. `incomplete` — never
  auto-replayed), `HistoryQuery` (bounded pagination, no dump-all), settings and
  limits contracts, pure `ConversationPolicy` (owner / project membership via
  oracle; viewer read-only; runtime append never a client op).
- Persisted roles are labels on untrusted content, never authority (test).

## J. Resource measurements

Not applicable in M4: no persistence implemented (schema gate). M3 retrieval
benchmarks stand (p50/p95/p99 @100/1k/10k = 4.5/5.9/8.4, 36/51/56, 83/100/113 ms;
RSS growth +0.5 MB over 200 queries). Contract/policy validation is pure
pydantic — microseconds; no background workers added. History benchmarks
(100/1k/10k messages: append latency, paginated reads, RSS, WAL/SHM) are
specified for M5 once v15 is authorized.

## K. Future integration contracts (documented, not implemented)

- Projects ↔ `/v1` API (M8): existing token→principal mapping; project ids as
  object-level authz scope, never credentials.
- Conversations ↔ runs: `run_id` on messages; supervisor context built from
  bounded history page + memory context block (both untrusted-labeled).
- Memory suggestions → project scope via `MemoryActorContext.project_id`.
- Sources/artifacts referenced by id only, with the M4-A1 accessibility check.
- GUI later: read-only projections of the above; no new authority.

## L. Verification

`tests/test_memory_m4.py`: 19 tests (A-residual + contracts + policies).
Full battery + CI counts in the delivery report. 1319-test baseline preserved.

## M/N. Restrictions honored

`ZERO_COST_RELEASE_LOCAL_PROVIDERS = ("ollama",)` unchanged; **zero paid API
consumption, zero model calls, zero live external requests**; no v15
implementation, no agent integration, no API endpoints, no GUI, no version
bump, no PR, main untouched.

**M4 stopped at the migration gate as designed; M4B (separately authorized)
implemented v15 with the corrections above — see
`docs/persistent-memory-engine-m4b.md`.**
