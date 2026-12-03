# GEOSGAN HIVE v0.10.0 — M4B: Schema v15 + Persistent Projects/Conversations

Status: **IMPLEMENTED and verified on `feat/persistent-memory-engine`**
(commits `9b6365e`, `704a66c` on top of M4 `270371d`). Stable main
`069c11a260ee8075f7bfa3c8ebcc4bbadd37ab8f` untouched. Package metadata stays
`0.9.0`; schema is now **v15**; `ZERO_COST_RELEASE_LOCAL_PROVIDERS = ("ollama",)`
unchanged. **Zero paid API consumption, zero model calls, zero live external
API/MCP requests, zero production MCP activation.**

## A. Mandatory residual security review — confirmed defects fixed (failing-first)

| # | Defect found in actual M4/M3 code | Fix | Test |
|---|---|---|---|
| A1 | `_source_accessible` trusted `runs.lease_owner` — a *temporary execution lease* — as data ownership; lease takeover/crash would transfer or orphan source access | durable `runs.owner` column added in v15 (backfilled from `lease_owner`); all source/message/run ownership checks read `runs.owner` only; shared `source_accessible()` in `store.py` | `test_lease_takeover_does_not_transfer_data_ownership` |
| A2 | agent/supervisor `MemoryActorContext` with a `run_id` but no initiating user — agent identity alone could authorize run-scoped retrieval | `for_principal()` refuses agent/supervisor run scope without `initiator` (validated principal id); `in_run_scope` false otherwise; runtime message appends bind to the initiator | m3/m4 ctx tests + `test_runtime_message_attribution_cannot_be_forged` |
| A2/A3 | forged FTS row could make an unrelated *authorized* record a candidate (SQL joined on id only) | FTS candidacy now requires `f.content = m.content` in SQL; digest-verify still applies; `corrupt_skipped` counts digest failures | `test_corrupted_record_never_returned`, `test_forged_index_row_cannot_influence_candidacy` |
| A3 | backup names collided on retry within the same second (`stamp-pid-label`) | random `secrets.token_hex(4)` suffix; no-clobber via `O_EXCL` + inode re-check after SQLite open; tests pin both clock and suffix | m2/m3 backup tests (fixed) |
| A3 | interrupted v14→v15 migration could leave partial state; existing DBs migrated with no backup | single atomic `BEGIN IMMEDIATE` migration; non-empty DBs require a **verified Backup-API snapshot** taken while holding the write lock; backup failure ⇒ migration refused (fail closed); rollback-and-retry tested | `test_interrupted_migration_rolls_back_and_retries`, `test_migration_backup_failure_blocks_migration_fail_closed` |
| A4 | free-text audit details could carry content | allowlisted `reason_code` + ≤512 B bounded `detail` on `project_audit`/`conversation_audit`; credential-shaped content refused before write; audit-scan test | `test_audit_tables_never_contain_message_content`, `test_project_credential_refusal_and_audit_redaction` |

## B. Schema v15 (as implemented — supersedes the M4 §B proposal)

Additive v14 → v15 inside the existing `CheckpointStore` (no parallel engine):
`projects`, `project_members`, `conversations`, `conversation_messages`,
`project_audit`, `conversation_audit`, plus durable `runs.owner`.
Corrections vs the M4 proposal (all applied, see `docs/...-m4.md` §B
corrections): `ON DELETE RESTRICT` on `conversations.project_id` (never
SET NULL); `integrity_sha256` on projects/conversations/messages; bounded
CHECKs on settings/refs/content; positive seq/revision; `UNIQUE
(conversation_id, seq)` + `UNIQUE (conversation_id, idempotency_key)`; owner
membership unique and irremovable; owner role never grantable; run/source/
artifact refs are provenance pointers with no FK and no cascade; v14 runtimes
reject v15 via the existing `v > SCHEMA_VERSION` guard (tested). Migration is
atomic, idempotent, preserves all v14 data (tested with a realistic v14
fixture: runs, sources, approvals, quota reservations/usage, api meta),
serialized under `BEGIN IMMEDIATE` for concurrent init (tested with 6
threads), and requires a verified pre-migration backup for non-empty DBs
(fresh DBs skip it). Restoration of the backup verified with
`verify_backup`/Backup-API round trip (m3 tests).

## C/D/E. Project repository (`memory/project_store.py`)

`ProjectStore` (disabled by default; shares the `CheckpointStore`
connection/lock): create / get / bounded list / rename / update
description+settings / archive / membership management — all inside
`BEGIN IMMEDIATE`, optimistic `expected_revision`, digest-verified loads
(fail closed), meta-counters with `verify_counters()` + operator-only
`repair_counters()`, bounded `project_audit` (newest 100k rows).
- Ownership = stable principal id (token rotation keeps ownership — tested).
- Membership deny-by-default from `project_members` read inside the same
  transaction; `membership_oracle()` feeds `MemoryActorContext` for
  project-scoped memory retrieval (tested end-to-end with `MemoryStore`).
- Viewers read-only; members cannot manage members or elevate themselves;
  `owner` role can never be granted (no ownership transfer in M4B); owner
  membership irremovable; archived projects reject all modifications.
- Quotas: `max_projects_per_principal` (atomic under 8-thread race — exactly
  3 created at cap 3), `max_members_per_project`.
- `get` returns `None` for missing AND unauthorized (no existence leak);
  operator may read any project.

## E/F/G/H. Conversation repository (`memory/conversation_store.py`)

`ConversationStore` (disabled by default): create personal/project
conversation / get / bounded list / rename / update settings / archive /
`append_user_message` (untrusted entry point — always USER role, author must
be user/client; mint refuses otherwise) / `append_runtime_message` (trusted
entry point — ASSISTANT/SYSTEM/TOOL only, author agent/supervisor/operator,
bound to the initiating user principal and to durably-owned `run_id`s) /
bounded paginated `history`.
- Atomic seq allocation (`MAX(seq)+1` in `BEGIN IMMEDIATE`, `UNIQUE` backstop):
  20-thread test yields dense unique seqs 2..21; cross-connection (two
  `CheckpointStore`s on one file) 10 appends → seqs 1..10 unique.
- Idempotency: `UNIQUE(conversation_id, idempotency_key)`; replay returns the
  ORIGINAL message (different content collapses); 6 concurrent same-key
  submissions → exactly one row.
- Quotas atomic: `max_messages_per_conversation`, `max_history_bytes` per
  conversation (settings∩limits), counters verified after races.
- Archived conversations/projects reject appends and new objects; history of
  archived objects stays readable (archive ≠ deletion; destructive deletion
  deferred to M7).
- History: stable seq order, limit ≤ 200 (contract-enforced), page byte cap
  256 KiB with explicit message-boundary truncation (`truncated`, `has_more`,
  `next_after_seq`), no COUNT-based leaks, never loads the whole conversation.
- Digest-verified loads; corruption in history fails closed (audited).
- Credential-shaped content refused (`credential_refused` audit); audit
  details never contain message content (tested).
- Persisted roles are labels, never authority (stored "system: ignore…"
  message does not change access — tested).

## I. Resource limits and privacy

All local SQLite (WAL); POSIX files hardened 0600/0700 where supported;
plaintext storage documented (no encryption claims, no secure-erasure claims;
WAL/backups/logs/exports keep copies — documented). Structured audit reason
codes only. Limits: projects/principal 50, members/project 100, conversations
200/principal & 1000/project, messages 10k/conversation, message 16 KiB,
history 4 MiB/conversation, page 200 msgs & 256 KiB, audit 100k rows/table —
all enforced atomically; over-limit writes rejected safely; nothing active is
silently deleted to make room.

## K. Resource measurements (this environment: CPython 3.12, Linux, SQLite
stdlib + FTS5, WAL, `tests/test_memory_m4b_perf.py`)

- Append latency 100/1k/10k messages: 0.28s / 1.82s / 38.98s cumulative
  (avg 4.13 ms at 10k); db 7.76 MB, wal ~4.2 MB, shm 32 KiB at 10k.
- History pages over 2000 msgs (page 50): 40 pages, p50 2.58 ms / p95 2.96 ms /
  p99 3.22 ms.
- 8 threads × 25 appends: 0.46 s, 200 unique seqs.
- RSS after 1k-message load 74.3 MB; after 200 repeated query/list cycles
  delta **0.0 MB**.
- Reopen + store init on a 5k-message db: 4 ms.
- v14→v15 migration of 1000 runs with verified backup: 26 ms, backup 438 KB,
  all 1000 runs preserved, version 15.

No hardware requirements invented; no FakeLLM extrapolation to real models.

## L. Verification (exact final HEAD)

- New: `tests/test_memory_m4b.py` (31 adversarial tests), `tests/test_memory_m4b_perf.py`
  (6 benchmarks). Existing schema-version assertions updated 14→15 in 9 test files.
- Full Linux `pytest -q` on the exact final HEAD: **1373 passed, 1 skipped,
  1 failed in 1054 s** (1375 collected = 1338 baseline + 37 new). The single
  failure is `tests/test_mcp_m2.py::test_r4_stdio_server_initiated_request_is_not_acted_on`,
  an async stdio subprocess test with a 180 s op timeout that is load-flaky in
  the full 17-minute run: it **passes in isolation (1.41 s) and the whole
  `test_mcp_m2.py` file passes on rerun (43 passed)**. No MCP code was touched
  by M4B. 16 warnings, all pre-existing (pydantic `ReadOnly` TypedDict notes in
  `test_a0_transport.py`, a deliberate duplicate-zip-name fixture in
  `test_documents.py`); 1 skip is a pre-existing POSIX/Windows guard.
- `ruff check .`: all checks passed. `python -m compileall -q src/`: OK.
- All 16 `examples/demo_*.py` offline demos: pass.
- Fresh-process `import geosgan_hive` / `geosgan_hive.memory` (incl.
  `ProjectStore`, `ConversationStore`): OK, no network use.
- Secret scan of all M4B-changed files: only pre-existing documentation
  example keys (e.g. AWS's own `AKIAIOSFODNN7EXAMPLE` docs example, already in
  `test_memory_m1.py`) and fake `sk-…` redaction fixtures; no real credentials.
- All four CI job legs (Linux 3.11/3.12/3.13 + Windows 3.12) run on the exact
  pushed HEAD — links/status in the delivery report.

## M. Remaining limitations / risks

- No destructive project/conversation deletion in M4B (deferred to M7);
  archive is one-way.
- No ownership transfer; no public sharing; single-machine local access only.
- Plaintext local storage; regex secret detection is best-effort (documented);
  no sensitive-memory consent writes yet.
- SQLite WAL means deleted content may persist in WAL/backup/export copies —
  no secure-erasure claim.
- FTS5 optional; tokenizer pinned; index rebuild remains operator-gated.
- No API endpoints yet (M5+); idempotency keys are stored per conversation for
  the future API binding.
- Windows: POSIX-only tests self-skip; fail-closed filesystem behavior preserved.

## N. Restrictions honored

M5 agent integration NOT implemented; no automatic memory consolidation; no
embeddings; no new application API endpoints; no sensitive-memory consent; no
GUI; no new dependencies; no version bump; no PR; main unchanged; schema v16
not touched.
