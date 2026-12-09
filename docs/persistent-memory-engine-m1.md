# GEOSGAN HIVE v0.10.0 — M1: Memory Contracts and Security Policy

Status: **implemented (contracts + policy only — no storage, no DB, no FTS5,
no agent/API integration, no model calls)**. Baseline: `docs/persistent-memory-engine-m0.md`
with the §14 corrections A1–A6 applied.

Everything in this milestone is **pure Python (pydantic only)** — no new
dependencies, no background workers, no embeddings, no external database. The
memory package (`geosgan_hive.memory`) is optional and disabled by default:
`import geosgan_hive` does **not** import it (verified by test).

## 1. What was implemented

| Module | Contents |
|---|---|
| `src/geosgan_hive/memory/contracts.py` | Strict typed contracts: `MemoryRecordInput` (untrusted), `TrustedMemoryRecord` + `mint_trusted_record()` (trusted-only constructor), `Principal` (stable identity), enums, bounds, canonical serialization + integrity digest |
| `src/geosgan_hive/memory/policy.py` | `MemoryPolicy` — pure deny-by-default authorization over 11 permissions × 4 roles |
| `src/geosgan_hive/memory/lifecycle.py` | `LifecycleState` transition map, retrieval eligibility, optimistic-concurrency revision contract, documented deletion effects |
| `src/geosgan_hive/memory/audit.py` | Bounded `MemoryAuditEvent` contract + `build_audit_event()` with redaction |
| `tests/test_memory_m1.py` | 47 adversarial tests |
| `docs/persistent-memory-engine-m0.md` | §14 corrections A1–A6 (stable identity, export integrity vs signature, Backup API, verified v13-rejects-v14 behavior, retrieval pre-filter + BM25 direction + bounded fallback, provenance ≠ truth) |

## 2. Contract layer (B/C)

**Two layers, never mixed.** `MemoryRecordInput` is the UNTRUSTED input: it has
`extra="forbid"` and physically cannot carry owner, origin trust, operator
approval, consent, permissions or retrieval eligibility — passing any of them
is a validation error. `TrustedMemoryRecord` can only be built via
`mint_trusted_record(actor, inp, ...)`, which derives ownership from the
validated actor `Principal`, maps origin explicitly (user→USER,
agent/supervisor→AGENT_SUMMARY/INFERRED), and refuses elevated trust
(`OPERATOR_APPROVED`, `SOURCE_VERIFIED`) from non-operator actors. Repetition
never raises trust.

- Seven memory types preserved; `WORKING` is rejected as persistable.
- `content` XOR `source_ref` (raw documents are never stored); both bounded.
- Bounds: content ≤ 4 000 UTF-8 **bytes**, provenance ≤ 2 048 bytes, metadata
  depth ≤ 4, ≤ 32 items per collection, no control chars/surrogates.
- `retention=expiring` requires `expires_in_seconds` and vice versa;
  `sensitive` persistence is refused in M1 (trusted consent lands in M7).
- Canonical serialization (`canonical_json`: sorted keys, compact separators)
  + sha256 `integrity_digest`. **A digest proves integrity (bytes unchanged),
  never authenticity** (A2).

## 3. Stable identity (A1)

Ownership is a stable principal id `kind:name`
(`operator|user|agent|supervisor|client`), **never** a bearer-token digest.
Token rotation/revocation therefore cannot orphan memories or transfer
ownership. Compatibility with the v0.9.0 application API: the future `/v1`
layer maps its authenticated token to a stable principal at the boundary
(seam documented for M8; no auth migration in M1).

## 4. Policy layer (D) — pure deny-by-default

`MemoryPolicy.allows(role, principal, op, *, record, project_id, target_owner,
in_run_scope, project_role_fn)` returns a `PolicyDecision(allow, reason)`.

- **OPERATOR**: full control.
- **CLIENT**: own records only; own global scope or projects where the
  injected membership oracle (`project_role_fn`) says member. Without an
  oracle, project-scoped access fails closed. `global` never means
  cross-project/cross-user. CONSOLIDATE/IMPORT are operator-only in M1.
- **SUPERVISOR**: READ/SEARCH within an active run scope (retrievable records
  only) + SUGGEST. Never commits.
- **AGENT**: READ/SEARCH within run scope + SUGGEST only. **Agents may never
  directly commit persistent memory** (CREATE/UPDATE/DELETE/... always denied).
- A principal cannot claim a role above its kind (anti-confusion check).
- Procedural memories are operator-only and **non-executable**.
- **Content-blind invariant**: the policy never inspects memory content, so
  memory can never grant tool permissions, authorize mutations, change
  financial policy or override system constraints (tested with a poisoned
  record).
- When a record object is present, the record's own project governs scope —
  an explicit scope argument cannot widen access.

## 5. Privacy / credentials (E)

- Reuses the existing `redact_secrets` utility (best-effort regex redactor —
  explicitly **not** a boundary; a test proves a sub-threshold secret is NOT
  caught, so no such claim is made).
- Audit `detail` is bounded (≤ 512 UTF-8 bytes), control-char free and run
  through `redact_secrets` at build time.
- Exception strings are redacted before audit/logging (pydantic renders
  `input_value`; tested).
- Sensitive persistence requires trusted explicit consent bound to the exact
  operation and content — a caller-supplied boolean is not proof. **Not
  implemented in M1** (input contract refuses `sensitive` outright).
- Plaintext local storage limitation documented; no encryption claims.

## 6. Lifecycle + audit contracts (F/G)

- Transitions: ACTIVE→{ARCHIVED, FORGOTTEN, DELETED, EXPIRED};
  ARCHIVED→{FORGOTTEN, DELETED, EXPIRED}; FORGOTTEN/DELETED/EXPIRED terminal.
- Only ACTIVE is retrieval-eligible (`is_retrievable`).
- Optimistic concurrency: mutations must carry `expected_revision == current`;
  success bumps revision by exactly 1 and recomputes the integrity digest
  (`prepare_update`). Conflicts are errors, never silent merges.
- Deletion effects documented (revisions tombstoned, index/cache invalidation,
  exports NOT recalled, audit keeps ids/digests only, WAL/backups may retain
  bytes — **no secure-erasure promise**).
- Audit events: actor (principal id), op, scope, outcome
  (ALLOWED / DENIED / VALIDATION_FAILED — authorization denial vs validation
  failure are distinct), optional memory_id + integrity digest, bounded
  redacted detail. **Never** raw content/credentials/prompts — structurally
  impossible (`extra="forbid"` rejects a `content` field). No DB writes in M1.

## 7. Verification

- `tests/test_memory_m1.py`: **47 passed** (adversarial: unknown fields, type
  confusion, oversized/nested metadata, surrogates + control chars, forged
  owner/origin/trust/consent, cross-project + cross-identity, agent writes,
  credential formats, lifecycle violations, expired/forgotten denial,
  canonical determinism, integrity mismatch, exception/audit leakage,
  memory-based escalation, zero-cost gate, core-import isolation).
- Full suite / ruff / compileall / demos / CI: see delivery report (branch
  `feat/persistent-memory-engine`).

## 8. Not implemented (by design, per scope)

Schema v14 migration, durable storage, FTS5, retrieval/query engine, agent
integration, API endpoints, consolidation, consent-bound sensitive writes,
GUI, version bump, PR. `ZERO_COST_RELEASE_LOCAL_PROVIDERS = ("ollama",)`
unchanged; **zero paid API consumption, zero model calls** in M1.
