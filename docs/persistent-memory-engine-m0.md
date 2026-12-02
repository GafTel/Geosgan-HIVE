# GEOSGAN HIVE v0.10.0 — M0: Persistent Memory Engine Architecture Proposal

**Planning only — no runtime implementation, no schema migration, no new
dependencies, no version bump, no PR.** Baseline: stable main `069c11a`
(v0.9.0, PR #9 merged), schema v13, 1180 Linux tests, 16 offline demos.

## 1. Baseline verification and reusable components

Verified: remote `main` = `069c11a260ee8075f7bfa3c8ebcc4bbadd37ab8f`; PR #9
MERGED with that merge commit; `pyproject` version `0.9.0`;
`SCHEMA_VERSION = 13`; 1180 tests collected; 16 demos; new branch
`feat/persistent-memory-engine` created from it.

Reusable (NO parallel persistence/execution engines will be built):

| Need | Existing component |
|---|---|
| Durable store, transactions, WAL, crash recovery, schema versioning/migrations | `CheckpointStore` (`src/geosgan_hive/checkpoints.py`, schema v13, `_migrate_*` pattern, `_recover_crashed`) |
| Object-level ownership, lease fencing, idempotency (meta CAS) | `runowner:`/`idem:`/`cancelreq:` meta helpers, `takeover_lease_gen` |
| Provenance, integrity digests, retention sweep, fixture labeling, locator redaction | `SourceRegistry` + `sources`/`source_audit` (W2/W6) |
| Approvals (atomic single-use, exact binding) | `ApprovalManager` + `approvals` |
| Authorization (deny-by-default policy), tool gateway | `ToolPolicy`, `ToolGateway` |
| Durable budgets / audit | `quota_*`, `api_*`, `record_*` audit tables |
| Usage tracking | `UsageTracker` |
| Orchestration (supervisor/agents), runs, leases | `orchestrator`, `factory.build_team`, `runs` table |
| HTTP API facade (loopback, bearer, roles, ownership) | `geosgan_hive.app` (`/v1`) |
| Zero-cost gate, model routing | `ZERO_COST_RELEASE_LOCAL_PROVIDERS`, routing gate |

## 2. Memory model (B)

Seven memory types, all strict typed records:

1. **Working memory** — current task context. *Temporary*: lives in the run's
   `RunContext`, never persisted as long-term memory.
2. **Conversational memory** — prior conversations + summaries of this
   conversation/project.
3. **Episodic memory** — completed tasks, decisions, outcomes (one record per
   run/episode, linked to `run_id`).
4. **Semantic memory** — reusable knowledge + verified source references
   (links to `sources.source_id`, never raw untrusted content as fact).
5. **Procedural memory** — approved workflows / lessons learned (operator-
   approved only; never executable).
6. **Project memory** — isolated per-project context, goals, progress.
7. **User preferences** — explicit, user-editable personalization (never
   silently inferred-and-persisted without consent).

Three storage tiers, explicitly distinguished:

- **Temporary context** — in-memory `RunContext` only (as today).
- **Durable execution state** — existing `runs`/ledger/approvals (unchanged).
- **Long-term memory** — new `memories` table (schema v14 proposal, §8).

Memory is NEVER an unrestricted dump: every record carries a bounded content
cap, a safe source reference option (instead of raw content), sensitivity
class, trust level, retention/expiry, and retrieval eligibility. Raw prompts,
full documents and raw tool outputs are not storable as memory content — only
bounded summaries or references.

## 3. Architecture (ASCII)

```
                 ┌──────────────────────────────────────────────┐
   agents ──────► │ Supervisor / orchestrator (existing engine)  │
   (tools:      │  + memory_tools: mem_recall, mem_suggest,   │
    mem_*)      │    mem_get (read-only recall + suggestion)   │
                 └───────────────┬──────────────────────────────┘
                                 │ bounded retrieval (query, scope,
                                 │ agent perms, token budget)
                 ┌───────────────▼──────────────┐
                 │ MemoryEngine (new, thin)     │  policy + lifecycle ops
                 │  - validation (typed record) │  - consolidation (opt-in)
                 │  - authorization (deny-def.) │  - audit rows
                 └───────────────┬──────────────┘
                                 │ bounded transactions
                 ┌───────────────▼──────────────┐
                 │ CheckpointStore (SQLite)     │  schema v14 (proposed):
   /v1 API ───► │  memories + memories_fts     │  memories, memories_fts (FTS5),
   (projects,   │  + existing v13 tables       │  memory_audit, memory_revisions
    conversations│                              │  — additive only, atomic migration
    memory CRUD) └──────────────────────────────┘
        ▲                    ▲
   REST /v1 (loopback,  │  optional local semantic index (disabled
   bearer, roles,      │  by default; no external service, no model
   object-level auth)  │  download; FTS5 lexical is the default)
                       └─ optional: local embedding table (balanced profile,
                          model via existing ollama routing + budgets, OFF
                          by default)
```

Component responsibilities:

- **MemoryEngine** (`memory.py`): typed record validation, lifecycle ops
  (create/retrieve/update/consolidate/archive/forget/delete/export/import),
  policy enforcement (who may write which type), audit. No execution logic.
- **Retrieval planner** (`memory_retrieval.py`): builds a bounded ranked
  candidate list (lexical FTS5 by default; optional semantic later), applies
  scope/permissions/type/trust/expiry filters, dedup, token-budget truncation.
  Never auto-injects all memories; returns a bounded context block clearly
  marked UNTRUSTED DATA.
- **Memory tools** (agent-facing, read-only recall + explicit suggest):
  `mem_recall`, `mem_get`, `mem_suggest` (suggestions go to a review queue /
  operator approval — agents cannot self-write persistent memory).
- **Store layer**: new tables in the SAME SQLite file (schema v14), reusing
  the existing migration framework (`_migrate_13_to_14`), WAL, locks, and
  crash recovery. No external database, no background service.
- **API facade**: `/v1` app gains `/v1/projects*`, `/v1/conversations*`,
  `/v1/memory*` endpoints reusing the existing auth/roles/ownership middleware.

## 4. Storage & low-resource strategy (C)

- **Default**: existing SQLite + **FTS5** (verified available in CPython's
  bundled SQLite 3.46.x: `PRAGMA compile_options` contains FTS5; MATCH query
  tested). Lexical BM25 ranking = deterministic, zero-dependency, cheap.
- All queries bounded (`LIMIT`, `max_bytes`, deadlines); transactions small
  and atomic; incremental index updates inside the same transaction as the
  write; lazy retrieval (only on explicit recall/supervisor request).
- **No mandatory vector DB, no persistent embedding service, no model
  downloads.** Optional local semantic search (small local model via the
  existing ollama routing + durable budgets) exists only in the balanced
  profile and stays disabled by default until resource/privacy/zero-cost
  validation (later milestone gate).
- Retrieval comparison: **lexical (FTS5)** — deterministic, auditable, cheapest;
  **semantic** — better recall, needs local model + privacy review, optional;
  **hybrid** — lexical candidates re-ranked by optional local semantic score,
  default remains lexical-only.

## 5. Memory contracts and lifecycle (D)

Typed record (`MemoryRecord`, pydantic, `extra="forbid"`):

```
memory_id        unique id (mem_<hex>)
owner_identity   token digest (who created/owns it)
project_id       scope (null = global user scope)
memory_type      working|conversational|episodic|semantic|procedural|project|preference
content          bounded text OR source_ref (sources.source_id) — never both raw docs
origin           user|agent_summary|inferred|external_source (+ run_id/tool if agent)
provenance_json  bounded structured provenance (hashes, links) — redacted
created_at / updated_at
sensitivity      public|internal|sensitive   (sensitive requires explicit consent)
trust            unverified|user_provided|operator_approved|source_verified
retention_policy + expires_at
revision         int + parent id (revision history in memory_revisions)
integrity_sha256 over canonical record
retrievable      bool (eligibility flag)
```

Lifecycle ops: create / retrieve / update (new revision, never in-place
overwrite of history) / consolidate / archive / forget (soft-delete +
retention sweep) / delete (hard delete + audit) / export (signed JSON) /
import (validated, provenance-checked).

Origin classes are never conflated: user-provided facts, agent-generated
summaries, inferred preferences and externally sourced info are distinct trust
levels; **inferred/model-generated memories are never treated as verified
facts**.

## 6. Privacy & security / threat model (E)

Threats and mitigations:

| Threat | Mitigation |
|---|---|
| Cross-project / cross-user leakage | project_id + owner_identity on every row; object-level authz on every read/write (same pattern as runs/sources); deny-by-default agent permissions |
| Credential/PII persistence | credential exclusion at validation (redact_secrets + deny-list), sensitive class requires explicit consent flag, locator/param redaction reused from sources |
| Memory poisoning (prompt injection stored and replayed) | retrieved memory is UNTRUSTED DATA, never instructions; never grants permissions/approvals/financial policy; injected-instruction detector on write (pattern scan) + on recall (marked inert) |
| Persistent prompt injection via summaries | agent summaries stored as `origin=agent_summary`, `trust=unverified`; only operator-approved consolidation promotes trust |
| Unauthorized preference changes | preference type writable only by the user/operator identity; agents may only `mem_suggest` |
| Unbounded growth | per-project and global caps, retention sweep (reuse sources sweep pattern), content caps |
| Auditability | `memory_audit` row per mutation (who/when/what-type/old-new hashes) |
| Safe export/backup | signed export (sha256 + owner), import validates signature + schema |
| Deletion honesty | **No secure-erasure promise**: SQLite WAL, backups, logs and prior exports may retain deleted bytes; deletion = logical delete + audit + retention sweep of FTS/index; documented limitation |

Retrieved memory never grants tool permissions, never approves operations,
never changes financial policy, never overrides system constraints.

## 7. Retrieval & context management (F)

Bounded retrieval pipeline: query → FTS5 lexical candidates (LIMIT cap) →
filters (project scope, agent permission, type, trust, sensitivity vs caller,
expiry, retrievable flag) → deterministic ranking (BM25 × trust weight ×
recency decay, all parameters config) → dedup by content hash → token-budget
truncation → context block marked `[untrusted memory — provenance only]`.

Contradictions/outdated/missing: higher-trust and newer win per deterministic
rule; contradictions are surfaced, not silently resolved; expired/archived are
excluded; missing → empty result (never fabricated). Supervisor shares only
the bounded block with delegated agents; isolation preserved (agents see only
their permitted scope). No automatic injection into every prompt — recall is
on-request + supervisor-curated.

## 8. Schema migration proposal (K) — v14 sketch (NOT implemented in M0)

Schema v13 is **not sufficient** for memory (no typed records/FTS/audit), so a
**v14 additive migration** is proposed for a later milestone (separate
authorization):

```sql
CREATE TABLE memories (
  memory_id TEXT PRIMARY KEY, owner_identity TEXT NOT NULL,
  project_id TEXT, memory_type TEXT NOT NULL, content TEXT,
  source_ref TEXT, origin TEXT NOT NULL, provenance_json TEXT NOT NULL DEFAULT '{}',
  created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
  sensitivity TEXT NOT NULL, trust TEXT NOT NULL,
  retention_policy TEXT NOT NULL, expires_at TEXT, revision INTEGER NOT NULL DEFAULT 1,
  parent_id TEXT, integrity_sha256 TEXT NOT NULL, retrievable INTEGER NOT NULL DEFAULT 1
);
CREATE INDEX idx_mem_owner ON memories(owner_identity);
CREATE INDEX idx_mem_project ON memories(project_id);
CREATE INDEX idx_mem_type ON memories(memory_type, retrievable);
CREATE INDEX idx_mem_expiry ON memories(expires_at);
CREATE VIRTUAL TABLE memories_fts USING fts5(content, memory_id UNINDEXED, tokenize='unicode61');
CREATE TABLE memory_revisions (memory_id TEXT, revision INTEGER, content TEXT,
  integrity_sha256 TEXT, changed_by TEXT, changed_at TEXT, PRIMARY KEY(memory_id, revision));
CREATE TABLE memory_audit (audit_id TEXT PRIMARY KEY, memory_id TEXT, op TEXT,
  actor TEXT, at TEXT, detail_json TEXT);
```

Properties: additive-only (v13 tables untouched); migration runs in ONE
transaction inside the existing `_migrate_13_to_14` hook (atomic; crash →
rollback and retry on next open, same as v3→v13 pattern); backward
compatible (v0.9.0 code ignores the new tables; `SCHEMA_VERSION` bump gated);
rollback = drop the new tables (only safe before any memory data exists —
documented); integrity = sha256 per record + per-revision; retention = sweep
job reusing the existing sweep pattern; backup = SQLite file copy + signed
export.

## 9. Consolidation & learning (G)

Controlled, opt-in consolidation only: periodic (config) or on-request
summarization of episodic/conversational memory into semantic memory — always
through the existing approval path (operator approves promotion), never
autonomous. Safeguards: hallucination guard (records require source_ref or
user/operator origin to be promoted), dedupe by content hash (no repeated
incorrect info), no self-reinforcing loops (trust never auto-increases from
repetition), growth caps, no destructive auto-updates (revisions are
append-only), no autonomous self-modification, no training, no executable
workflow generation.

## 10. Conversation/project integration (H)

Future `/v1` contracts (reuse app auth/roles/ownership middleware, run-style
object-level authz):

- `POST/GET /v1/projects`, `GET /v1/projects/{id}`
- `POST /v1/conversations` (project-scoped), `GET /v1/conversations/{id}`,
  `GET /v1/conversations/{id}/history`
- `GET /v1/memory/search?q=&project=&type=&limit=` (bounded recall)
- `GET /v1/memory/{id}`, `PATCH /v1/memory/{id}` (user/operator edit → new revision)
- `POST /v1/memory/{id}/forget`, `DELETE /v1/memory/{id}` (audited)
- `POST /v1/memory/export`, `POST /v1/memory/import` (signed)
- `GET/PATCH /v1/memory/settings` (retention, caps, profile)

No GUI, no public remote access.

## 11. Zero-cost (I) and resource strategy (J)

`ZERO_COST_RELEASE_LOCAL_PROVIDERS = ("ollama",)` preserved. Memory adds no
paid inference/embeddings/external storage/cloud; any model-assisted op (e.g.
optional consolidation/semantic) goes through existing routing + durable
budgets + zero-cost gate. No external sync by default; no live external
API/MCP; no production MCP.

Profiles (proposed, not implemented): **lightweight** = SQLite + FTS5 lexical,
bounded context, sequential; **balanced** = + optional local semantic retrieval
+ controlled consolidation; **performance** = larger budgets + optional local
acceleration. Acceptance benchmarks (measured vs the v0.9.0 baseline, no
invented numbers): idle RAM/CPU, memory DB size, retrieval latency,
indexing latency, peak RAM, repeated-run growth, large-history retrieval,
concurrent access, startup time.

## 12. Implementation roadmap (L)

1. **M1 — Contracts & policy**: `MemoryRecord` model, types, sensitivity/trust
   classes, lifecycle ops (in-memory + validation), deny-by-default permissions,
   audit schema design. Adversarial: type confusion, oversized content, forged
   origin/trust, credential in content.
2. **M2 — Storage & migration v14**: additive migration (atomic, rollback-
   tested, crash-recovery-tested), FTS5 index sync, integrity digests,
   retention sweep. Adversarial: migration crash mid-way, corruption detection.
3. **M3 — Retrieval & indexing**: bounded lexical retrieval, filters, ranking,
   dedup, budget truncation, UNTRUSTED marking. Adversarial: injection in
   stored content, cross-project leakage, expired/archived access, huge
   histories, concurrent reads.
4. **M4 — Conversations & projects**: project/conversation identities, API
   contracts, ownership authz, history. Adversarial: cross-project access,
   ownership spoofing.
5. **M5 — Agent integration**: memory tools (recall/get/suggest), supervisor
   bounded sharing, suggest→approval flow. Adversarial: agent self-write
   attempts, permission escalation via memory, poisoning replay.
6. **M6 — Consolidation**: opt-in summarization through approvals, revision
   history, growth caps. Adversarial: hallucinated promotion, self-reinforcing
   errors, destructive updates.
7. **M7 — Privacy & memory management**: consent for sensitive, redaction,
   forget/delete/export/import, audit, deletion-limitations doc. Adversarial:
   export tampering, import poisoning, PII persistence, WAL/backup leakage doc.
8. **M8 — API integration**: `/v1` memory endpoints behind existing auth.
   Adversarial: unauthenticated access, privilege escalation, rate/size abuse.
9. **M9 — Final audit + release**: benchmarks vs v0.9.0 baseline, zero-cost
   gate, full CI, wheel verify, release prep.

## 13. Remaining risks

- FTS5 availability varies by SQLite build (mitigation: runtime capability
  check, graceful lexical fallback via LIKE with bounds — decided at M2).
- Semantic retrieval (optional) needs a validated local model + privacy review —
  stays disabled by default; zero-cost gate applies.
- Deletion is logical, not cryptographic (WAL/backups/exports) — documented, no
  secure-erasure claims.
- Memory poisoning is mitigated, not eliminated — recall always marked untrusted.
- No full dependency lockfile yet (carried from v0.9.0) — memory adds no new
  mandatory deps.
