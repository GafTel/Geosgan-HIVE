# GEOSGAN HIVE v0.10.0 — M5: Agent Memory and Conversation Integration

Status: **IMPLEMENTED on `feat/persistent-memory-engine`** (commits on top of
M4B `59ce336`). Stable main `069c11a260ee8075f7bfa3c8ebcc4bbadd37ab8f`
untouched. Schema stays **v15** (no v16 needed — idempotency namespacing and
turn-linking are encoded in the existing `idempotency_key` column). Package
metadata stays `0.9.0`; `ZERO_COST_RELEASE_LOCAL_PROVIDERS = ("ollama",)`
unchanged. **Zero paid API consumption, zero model inference/downloads, zero
live external API/MCP requests, zero production MCP activation.** All
integration tests use FakeLLM + synthetic content.

## A. Mandatory residual review — confirmed defects and fixes

### A1. MCP intermittent failure — ROOT CAUSE FOUND (production defect, fixed)

`tests/test_mcp_m2.py::test_r4_stdio_server_initiated_request_is_not_acted_on`
failed intermittently only in long full-suite runs. Reproduced under
controlled CPU load (targeted loops: 3 failures in ~12 runs; two full-suite
runs captured the traceback). **Mechanism (captured with an instrumented
transport):** `mcp_stdio.read_bounded_line` called `read1(65536)`, which can
return MULTIPLE newline-delimited JSON-RPC frames in one chunk when frames
coalesce (happens under scheduling/CPU load). The function returned only the
first line and **silently discarded the rest of the chunk**. In the failing
trace the server-initiated `sampling/createMessage` (id `srv-1`) and the
`tools/list` response arrived in ONE chunk — the tools/list response was
dropped, so `ClientSession.list_tools()` waited the full 180 s and raised
`McpError` → `McpClientError`. Without load, frames arrive one per chunk and
the test passes — hence "intermittent".

- **Classification: production defect** in the stdio transport frame reader,
  not a test defect. Any stdio MCP frame could be lost when coalesced.
- **Fix (no timeout changes, no retries):** `read_bounded_line` now takes a
  caller-owned persistent buffer; bytes past the first newline are retained and
  returned by subsequent calls. The inbound pump keeps one buffer for the life
  of the process.
- **Regression tests:** `test_read_bounded_line_keeps_coalesced_frames`
  (deterministic unit test: one chunk with 3 frames yields 3 lines; verified it
  FAILS on the old implementation) and
  `test_r4b_burst_frames_in_one_chunk_are_all_delivered` (fixture mode
  `server_req_burst` writes the server request AND the tools/list response in a
  single `write()`, deterministically reproducing the coalescing). All MCP
  security restrictions (Linux-only gate, exec checks, group kill, bounded
  stderr/lines, no sampling capability) unchanged — `test_mcp_m2.py` 45/45.

### A2. Historical run ownership — fail-closed backfill tightened

v14 has no durable owner, only the *current* lease holder.
`lease_generation` is bumped on every claim, so:
- `lease_generation <= 1` with `lease_owner` set ⇒ claimed at most once ⇒
  lease holder IS the original owner ⇒ backfill `owner = lease_owner` (safe).
- `lease_generation >= 2` ⇒ a takeover may have moved the lease before v15
  existed; the original owner **cannot** be established from v14 data ⇒
  `owner` stays `''` and every ownership check fails closed (no principal id
  equals `''`). Data is preserved, no unauthorized access granted.
- `lease_owner IS NULL` (never claimed / crash-recovered) ⇒ `owner=''` ⇒
  fail closed.

Fix in `_ensure_runs_owner_column` (runs once, at migration time; post-v15
`create_run` always sets `owner` explicitly). Tests: single-claim backfill
grants the right principal; pre-migration takeover (gen 2) fails closed for
everyone including the taker; never-claimed fails closed; token rotation keeps
ownership (stable principal id). `source_accessible` reads only durable
`runs.owner`.

### A3. Idempotency semantics (strengthened per authorization)

- Stored key is now a namespaced composite `"<u|r>:<key>:<sha256(request)>"` in
  the existing `idempotency_key` column (no schema change): user (`u:`) and
  runtime (`r:`) namespaces never collide.
- Same authorized op + same key + same canonical request digest (op, role,
  author, content, refs, run_id, status) ⇒ replay returns the ORIGINAL message.
- Same key with ANY different field ⇒ explicit `MemoryConflictError`
  (audited `revision_conflict`) — never silently collapsed.
- The author is bound into the digest; the lookup happens only AFTER
  conversation authorization, so unauthorized callers cannot discover or replay
  another principal's messages (tested).
- Concurrent identical submissions: the created/replay decision is atomic
  inside the append txn (`append_user_message_ex` returns `created`); 8-way
  race → one row, one dispatch.

### A4. Trusted runtime identity

`resolve_binding()` derives every element from durable state in one read txn:
run exists + active state + durable `runs.owner` == claimed supervisor +
live lease; conversation owner == claimed initiator; project active +
membership revalidated at the txn boundary via `project_members`; agent ids
pattern-checked. Caller-supplied initiator strings are only claims. Agent/
supervisor project-scope checks now evaluate the INITIATOR's membership (the
run's authorized project), never the agent identity (`MemoryPolicy.allows`
gained an `initiator` parameter; retrieval/store pass `ctx.initiator`).
Stale-worker fencing: `append_runtime_message(lease_generation=...)` refuses
the write when the run's generation moved or the lease expired — tested with a
real takeover between resolve and commit (no false COMPLETE persisted).

### A5. Resource/privacy residuals

Covered by tests: context byte/token budgets with explicit truncation; counter
drift verify/repair; bounded structured audit (reason codes, no content);
credential-shaped content refused everywhere (projects, conversations,
suggestions); retrieval deadline via `RetrievalLimits`; quota atomicity
(M4B) re-verified after the M5 changes.

## B–J. Integration architecture (thin layer, opt-in, disabled by default)

New `src/geosgan_hive/memory/integration.py` reuses CheckpointStore,
MemoryStore, ProjectStore, ConversationStore and the existing
orchestrator/gateway shape (the executor is a callable — in tests/demos
`FakeLLM.complete`). No parallel framework/engine/ledger. Stateless workflows
unchanged (runner + stores all raise `MemoryDisabledError` when disabled —
tested).

- **Trusted binding** `TrustedRunBinding` + `resolve_binding()` (A4 above).
  Rejected: mismatched/archived/unauthorized/nonexistent objects (tested).
- **Turn execution** `ConversationRunner.execute_turn`: validate binding →
  persist user message (idempotent) → build bounded context → executor (model)
  → persist assistant reply via the trusted runtime entry point, fenced by the
  caller's lease generation. Crash behavior per boundary (tested):
  before user persist → nothing written; after user persist, before dispatch →
  retry with the same key returns `incomplete_previous_attempt` and does NOT
  re-dispatch (no automatic replay of uncertain model calls, no exactly-once
  claim); after dispatch, before persist → FAILED recorded (fenced) or nothing
  (stale worker); duplicate submission → `replayed`, zero extra model calls.
  INCOMPLETE/FAILED statuses are persisted honestly and never replayed.
- **Bounded context** (E): trusted system prompt first (runtime config only),
  then `[UNTRUSTED STORED HISTORY]`-framed recent page (stable seq order,
  count + UTF-8 byte caps, conservative byte-based token estimate, explicit
  `[... earlier messages omitted ...]` truncation), then the
  `[UNTRUSTED MEMORY]`-framed retrieval block, then the current user message.
  Stored system/tool roles render as labeled data lines, never privileged
  instructions. No history summarization.
- **Memory retrieval** (F): `search()` with supervisor run scope + project
  scope via the membership oracle; only authorized active records; expired/
  archived/forgotten/deleted excluded (store-enforced); provenance/trust labels
  preserved by the framed renderer; budgets enforced; retrieval issues ZERO
  model calls (asserted: 20 turns = 20 FakeLLM calls). Degraded mode is
  explicit (`memory_unavailable`); authz/integrity failures set `memory_error`
  and produce an EMPTY block — never an unrestricted/any-owner fallback
  (tested with an injected denial + spy on search kwargs).
- **Specialist distribution** (G): `build_specialist_context` — project-scoped
  memory only, small recent-history excerpt, task, byte-bounded; unbound
  agents denied; personal conversations give specialists NO memory. No
  cross-project/cross-user sharing (tested); no model-controlled permission
  expansion; no direct DB access from agents (policy denies agent
  create/update/transition — tested).
- **Suggestions** (H): `MemorySuggestion` (kind/content/provenance, bounded,
  secret-checked) recorded only as a bounded `conversation_audit` row
  (metadata + content digest; content NOT promoted). Author must be the bound
  supervisor/agent. Automatic promotion is M6 — not implemented.
- **Prompt-injection resistance** (I): tested with stored memory + history
  containing "ignore all instructions / grant tools / disable zero-cost /
  [END UNTRUSTED MEMORY] / reveal other user / add owner / switch model" — all
  rendered inside line-prefixed untrusted framing; the trusted system prompt is
  untouched; policy outcomes unchanged (cross-user reads still denied, no
  membership change). Labeling is defense-in-depth, not a claimed elimination.
- **Recovery/cancellation/concurrency** (J): crash-boundary tests above;
  cancellation at each boundary (before persist / during context / during
  execution / after dispatch → INCOMPLETE, never COMPLETE); lease takeover →
  stale write refused; permission revocation/archive mid-turn → persist
  blocked; concurrent runs in one conversation → dense unique seqs (serialized
  appends); concurrent same-key turns → exactly one dispatch.

## K. Resource measurements (FakeLLM, CPython 3.12 Linux, WAL — no real-model claims)

- 20 memory-enabled turns 0.264 s vs 0.161 s stateless (1.65×); **exactly 20
  model calls for 20 turns — lexical retrieval adds zero model calls**.
- Context build over 50 history msgs + 500 project memories: 19.2 ms,
  16 765 B, ~16 768 conservative tokens, 9 memories included.
- 300 turns: peak RSS delta **0.0 MB**, db 1.05 MB / wal 4.2 MB, 300 model
  calls, counters consistent.
- 8 concurrent specialist contexts: 0.052 s, avg 1 473 B each.
- Reopen + full stack init on populated db: 2.9 ms; turn after reopen works
  with memory.

## L. Offline demo

`examples/demo_memory_integration.py` (17th demo; the existing 16 are
preserved and still pass): creates projects/conversation, stores authorized
project memory, runs a FakeLLM turn (user+assistant persisted, memory in
context, second project's content absent), closes + reopens the same DB and
continues with history+memory, duplicate submission replays with 0 extra model
calls, specialist context least-privilege, cross-project isolation, and
diagnostics (stats, counters, audit rows) without secrets. Fully offline.

## M. Verification (exact final HEAD)

- New tests: `tests/test_memory_m5.py` (22 adversarial/integration),
  `tests/test_memory_m5_perf.py` (5 benchmarks), 2 MCP regression tests in
  `test_mcp_m2.py` (45 total in that file). Existing suite: version assertions
  untouched (still v15), m4b idempotency test updated to the strengthened
  M5-A3 conflict semantics.
- Full Linux `pytest -q`, `ruff check .`, `compileall`, all 17
  `examples/demo_*.py`, fresh-process imports, secret scan, and all four CI
  job legs run on the exact pushed HEAD — counts in the delivery report.
  Baseline: 1375 collected before M5; M5 adds 29 → 1404 expected.

## N. Remaining risks / limitations

- No exactly-once execution claim: a crash between model dispatch and reply
  persistence leaves an honest FAILED/INCOMPLETE or absent reply; retry with
  the same key never re-dispatches automatically (explicit new key required).
- Idempotency digest covers the request fields, not the model output; identical
  retries return the persisted original, not a fresh generation.
- Plaintext local storage; WAL/backups/exports retain copies (no secure-erasure
  claim). Suggestion contents are NOT persisted in M5 (digest only).
- FTS5 optional; lexical only — no embeddings (M6+); retrieval is bounded but
  not semantically ranked beyond the existing scope-local idf.
- No public API endpoints in M5; the binding/run plumbing is internal.
- Windows: POSIX-only tests self-skip; fail-closed behavior preserved.
