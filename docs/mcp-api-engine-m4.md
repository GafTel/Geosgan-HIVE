# GEOSGAN HIVE v0.9.0 — M4: Durable MCP Approvals and Execution Safety

Milestone M4 of the MCP & API Engine. Builds on M1–M3 (`docs/mcp-api-engine-m1.md`
… `-m3.md`). **No parallel approval engine**: everything below reuses the existing
`ApprovalManager`, `ToolGateway`, `ToolPolicy`, `CheckpointStore` (approvals +
execution ledger tables) and lease fencing.

**Status: offline/simulated only.** Real external MCP dispatch stays BLOCKED
(`REMOTE_DISPATCH_ENABLED = False`), production stdio stays blocked, the
production agent catalog still exposes no `mcp_*` tools, no version bump,
**schema v13 unchanged (see §3)**, no new runtime dependencies.

## 1. A. M3 residual audit — findings and fixes (failing-first tested)

1. **jsonschema error messages leaked argument VALUES (confirmed defect, fixed).**
   `mcp_args.validate_tool_args` embedded `exc.message[:200]`, and jsonschema
   messages quote the offending value (`'sk-…' is too short`). The M3 adapter
   sanitized it at the gateway boundary, but the exception object itself carried
   the value (any `str(exc)` in logs/audit would leak it). Fix: the error now
   contains only the failing validator keyword (`validator: 'minLength'`) —
   never the message, never the path (keys). Regression test:
   `test_m4_args_error_never_contains_argument_values` (fails on the old code —
   verified: old message contained the secret).
2. **Audit `bytes_out` undercount — telemetry-only, NOT budget-relevant
   (verified, no code change needed).** `bytes_out` is the `state["wire"]` delta
   during `resp.read()` only; body bytes that arrive together with the response
   headers are not in that delta. The security-relevant invariants are elsewhere
   and unaffected: the wire cap in `_LimitedRaw` is enforced on the CUMULATIVE
   counter across every read (socketpair-tested), and durable per-scope byte
   budgets charge the conservative reserved `max_wire_bytes` up front,
   increment-only, never refunded (`reserve_api_request`). Regression test:
   `test_m4_durable_byte_budget_charges_conservative_max_not_telemetry`.
3. **Rebind/dispatch race (hardened).** The `_rebind_lock` previously covered
   only the re-bind + binding read; the actual SDK dispatch ran outside the lock,
   so a concurrent `tools/list_changed` re-bind could swap bindings while an
   older binding was mid-dispatch. Fix: the lock is now held across the WHOLE
   dispatch (stale check → re-bind → decision re-check → approval verification →
   arg validation → SDK call), and the decision is re-evaluated against the fresh
   binding after a re-bind. Regression test:
   `test_m4_rebind_lock_serializes_whole_dispatch` (a mid-flight capability
   removal is only observed after the in-flight call completes, then fails
   closed; on the old code the re-bind happened while the first call was still
   dispatching).
4. **Atomic registration**: collision checks (catalog + within the planned set)
   run before any `catalog.register`; a collision aborts with nothing added
   (regression-tested in M3).
5. **Cancellation reaches the physical HTTP worker**: verified by the R3/M3
   tests (cancel honored < 4 s against a 5 s server sleep; the cancelled request
   is audited exactly once as `error`/`TransportCancelledError`, never `ok`,
   never retried).
6. **Production activation blocks preserved**: `REMOTE_DISPATCH_ENABLED=False`,
   `allow_remote_dispatch` / `allow_experimental_stdio` remain test-only behind
   the loopback fixture boundary; without a wired `approval_verifier` the manager
   denies every approval-gated dispatch (fail closed) — regression-tested in M4.
7. **fork-spam cleanup ≠ bounded process creation**: the 10-descendant group-kill
   test proves cleanup of *existing* descendants, NOT a bound on creation rate
   (RLIMIT_NPROC was deliberately dropped in R5 because it breaks threaded
   parents per-UID). Residual risk documented: a malicious stdio executable can
   still fork-bomb within the Linux-only experimental path; production stdio
   remains blocked. PDEATHSIG + process groups are explicitly NOT a sandbox.

No critical or high-severity defect remained unresolved within scope.

## 2. B/C. Durable MCP approval integration (design)

Wiring (offline/tests only; `build_tool_gateway` unchanged):

- `register_mcp_tools` now registers **both** `ALLOWED` (read-only;
  `requires_approval=False`) and `ALLOWED_WITH_APPROVAL` (mutating;
  `requires_approval=True`) tools. `DENIED` tools (forbidden / unknown or paid
  cost / disabled server / MCP globally off) are never registered — calling them
  fails closed at the gateway as "unknown tool — denied".
- `McpToolAdapter.approval_context(args)` produces the approval's
  `operation`/`target`/`preconditions`. The approval row additionally binds
  (existing v13 columns): `run_id`, `task_id`, `agent`, `tool` (namespaced name),
  `tool_version` = capability **binding digest** (64-hex), `args_sha256` =
  canonical args digest, `args_json` = bounded + secret-redacted payload
  (hash-only in `metadata_only` mode), `expires_at`, `status`, `consumed_at`.
  `preconditions_json` carries the MCP binding block: server id + server identity
  digest, transport kind + transport identity, protocol revision (pinned
  2025-06-18), tool name, namespaced name, binding digest, input-schema digest,
  operator side-effect class, policy version, max output bytes, and the cost
  classification + operator attestation evidence. Server-provided annotations
  appear NOWHERE in the binding.
- Gateway flow (unchanged code path, now reachable for MCP): policy check →
  validation → reservation → `_obtain_approval` creates a PENDING approval and
  suspends **without dispatch** (no session is even opened — verified by fixture
  hit counts) → operator decision (`ApprovalManager.decide`, CLI-only operators)
  → revalidation of current policy + lease immediately before execution →
  `_start_execution` = `CheckpointStore.start_execution`, which **atomically in
  one SQLite transaction** consumes the approval (single-use, APPROVED-only,
  args-hash/tool-version/run/agent/tool/task-bound, expiry-checked) and inserts
  the ledger start row (duplicate execution id aborts before any write) → the
  gateway sets `ctx.approval_id` → the adapter forwards it to
  `McpSessionManager.call_tool(..., approval_id=...)` → the manager re-verifies
  via `make_mcp_approval_verifier(store)` that the approval is **consumed** and
  matches server/tool/binding-digest/args-digest/run → dispatch → bounded,
  untrusted-marked output → ledger finish → audit event.
- Approval never overrides DENIED: DENIED tools are unregistered AND the manager
  re-raises the DENIED decision even if an approval id is supplied
  (regression-tested with a forged approval id).
- `make_mcp_approval_verifier(store)` is the only verifier factory; production
  wiring never sets one, so approval-gated dispatch is impossible in production
  (fail closed).

## 3. E. Database migration gate — determination: schema v13 SUFFICES

The existing `approvals` table (v13) already has dedicated columns for
`run_id`, `task_id`, `agent`, `tool`, `tool_version`, `operation`, `target`,
`args_json` (redacted/bounded), `args_sha256`, `preconditions_json` (4 KB cap),
`preview`, `status`, `expires_at`, `decided_by/at`, `consumed_at`, and
`tool_executions` binds `execution_id` + `approval_id` + lease owner/generation
atomically via `start_execution`. The complete MCP binding fits in
`preconditions_json` (hex digests + short enums, well under 4 KB) without
overloading or weakening any field; no raw argument values are persisted beyond
the existing redacted/bounded payload, and `metadata_only` persist mode keeps
hash-only. **No migration was needed; none was performed.** Had a column been
missing, M4 would have stopped with a migration proposal instead.

## 4. D. Crash recovery and uncertain effects

- Crash **before approval**: no approval row, no ledger row (tested).
- Crash **after approval, before dispatch/consume**: approval stays
  `approved`; consumption is single-use and bound — a replay with the same
  execution id or wrong args hash fails; operator resolution never auto-repeats
  the mutation (a new call creates a NEW approval — tested).
- Crash **after consume + ledger start, during execution**: ledger row exists
  with status `started`; a timeout marks a mutating execution `unknown` —
  **never automatically replayed** (fixture hit counter proves exactly one
  physical effect; same-execution-id retry refused — tested).
- Crash **after the simulated effect, before completion persistence**: same
  `unknown` handling; no exactly-once claim is made for external effects.
- `test_m4_crash_points_and_no_auto_replay` and
  `test_m4_timeout_during_mutation_marks_unknown_never_replays` cover the matrix.

## 5. F. Offline integration + adversarial coverage (`tests/test_mcp_m4.py`, 16 tests)

Full simulated workflow (request → suspend-without-dispatch → operator inspects
exact scope incl. binding preconditions + preview with full args hash → approve →
revalidate → atomic consume + ledger start → exactly one dispatch → persisted
result/audit), plus adversarial tests: modified args (verifier + store level),
capability drift after approval, expired approval, concurrent consumption
(single-use), cross-agent and cross-run substitution, lease loss after approval,
paid/unknown-cost and forbidden tools (never registered, forged approval useless),
production bypass attempts (no verifier, kill switches), missing SDK (M3),
jsonschema value leak, telemetry-vs-budget accounting, rebind-lock serialization.

## 6. G. Resource efficiency

- No new background threads, polling loops or persistent sessions: the approval
  wait reuses the gateway's existing bounded wait; MCP sessions remain per-call
  and short-lived (open → dispatch → close).
- The optional `mcp` SDK is imported lazily — building the production gateway
  with MCP enabled but no MCP tools does NOT import `mcp` (subprocess-tested);
  core imports work with the extra blocked (M3 test).
- SQLite storage/execution infrastructure reused as-is (schema v13); sequential
  execution compatibility preserved (no gateway flow changes beyond the
  approval-id handoff).
- Bounded memory: all payloads capped (args 64 KB, outputs per binding/spec,
  preconditions 4 KB, preview 2 KB); the rebind lock adds no buffering.
- Test: no lingering non-tool threads after a gateway call.
- **Future design requirements (NOT implemented in M4)**: lightweight / balanced /
  performance execution profiles for older hardware; hardware detection and GUI
  performance profiles are explicitly out of scope.

## 7. H. Financial guarantees

`ZERO_COST_RELEASE_LOCAL_PROVIDERS = ("ollama",)` unchanged. Approval is
permission, not zero-cost evidence: cost classification comes only from operator
config (`cost_class` + attestation flags recorded in the approval binding);
`unknown`/`paid` are DENIED and approval can never override. No paid requests, no
live external MCP connections, no real inference, no executable activation in
M4 — all tests use loopback/stdio fixtures.

## 8. I. Verification

- Full suite: **1126 passed, 1 skipped, 16 warnings** (1110 + 16 new; skip =
  sandbox IPv6; warnings = the pre-existing 15 TypedDict + 1 intentional fixture,
  none suppressed). One pre-existing load-sensitive stdio test flaked once in a
  heavy combined run and passes consistently otherwise (also flaked pre-M4);
  not a regression.
- `ruff check .` clean; `compileall` clean; 15/15 demos OK; socket-denied import
  OK; `mcp`-blocked import fail-closed OK; secrets scan = intentional fakes only.
- CI: four jobs on the exact final HEAD — see the delivery report.

## 9. Limitations

- Approval-gated MCP execution is demonstrated offline only; production external
  mutations remain blocked (kill switches + no production verifier + no MCP tools
  in the production catalog).
- Per-call sessions (no session reuse) — deliberate safety choice.
- Uncertain external effects are recorded `unknown` and never auto-replayed; no
  exactly-once external execution is claimed.
- stdio remains experimental, Linux-only, not a process sandbox; descendant
  cleanup is proven but creation is not rate-bounded.
- MCP output remains provenance, not factual verification.

## 10. Files changed in M4

- `src/geosgan_hive/mcp_args.py` — error message no longer contains values/paths
- `src/geosgan_hive/mcp_client.py` — rebind lock across whole dispatch;
  `approval_verifier` + `call_tool(approval_id=...)`; `_tool_decision` returns
  the decision (DENIED still raises); `_verify_approval`
- `src/geosgan_hive/mcp_tools.py` — ALLOWED_WITH_APPROVAL registration with
  `requires_approval=True`; `approval_context` binding; `make_mcp_approval_verifier`;
  adapter forwards `ctx.approval_id`
- `src/geosgan_hive/tool_gateway.py` — `ToolExecutionContext.approval_id` (set by
  the gateway only, after atomic consume+ledger-start)
- `src/geosgan_hive/__init__.py` — export `make_mcp_approval_verifier`
- `tests/test_mcp_m4.py` (new, 16 tests); `tests/test_mcp_m2.py` (fixture:
  `slow_short` mode, `tool_calls` counter); `tests/test_mcp_m3.py` (M4 registration
  semantics + suspend/deny test; `make_env` gains `approval_expiry`/`with_verifier`)
- `docs/mcp-api-engine-m4.md` (this file)
