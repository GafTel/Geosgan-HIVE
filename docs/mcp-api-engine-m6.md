# GEOSGAN HIVE v0.9.0 — M6: Application API Architecture Proposal (PLANNING ONLY)

M6 is **architecture planning only — no server is implemented**. Everything below
is a proposal for explicit later authorization. No new dependencies are installed,
no code is served, schema v13 unchanged, no version bump, main untouched.

## 1. B. Roadmap reconciliation and reusable components

The M0 application-API requirements (runs, agents/models selection, task
submission, collaboration events, usage/quotas, approvals, cancel/resume, sources,
capabilities, REST+SSE, loopback-only, explicit auth) are **fully covered by
existing backend components** — the M6 server is a thin, versioned HTTP facade over
them. No second supervisor, execution engine, authorization engine, approval
manager or persistence system is introduced:

| Requirement | Existing component to reuse |
|---|---|
| Runs, tasks, leases, crash recovery | `CheckpointStore` (runs, `create_run`, `takeover_lease_gen`, `_recover_crashed`), `RunContext` |
| Agent/supervisor execution | `build_team`, `Supervisor.run`, `orchestrator` |
| Authorization | `ToolGateway` + `ToolPolicy` (unchanged; API calls never bypass it) |
| Approvals | `ApprovalManager` + `approvals` table + atomic `start_execution` |
| Execution ledger / budgets | `tool_executions`, `api_reservations`/`api_usage`, `reserve_tool_durable` |
| Sources / citations / documents | `SourceRegistry` + `sources` table, `source_tools`, `DocumentReader`/provenance |
| Usage / quotas | `UsageTracker`, quota engine, `api_audit` |
| Outbound / MCP safety | `SecureHttpClient`, `OutboundAuthorizer`, `ApiSession`, MCP kill switches |
| Config | `HiveConfig` / `agent_config.py` (pydantic, extra=forbid) |

## 2. C. Versioned API surface (proposal; `/v1` prefix, all JSON, bounded)

Implemented-backend vs future is marked per endpoint:

- `GET /v1/health`, `GET /v1/ready` — liveness/readiness (backend: config + store open)
- `GET /v1/capabilities` — effective capabilities: platform, enabled tools per
  agent, providers, documents, MCP state (disabled/blocked), zero-cost gate —
  **never credentials** (backend: config introspection; CLI `--capabilities` exists)
- `POST /v1/runs` — idempotent task submission: `Idempotency-Key` → deterministic
  `run_id`; body = task + agent selection (manual or automatic) + optional model
  override within policy (backend: `create_run` + `build_team`)
- `GET /v1/runs/{id}` — status, result, state (RUNNING/COMPLETED/FAILED/…)
- `GET /v1/runs/{id}/events` — bounded collaboration/tool/approval events
  (backend: RunContext events + audit tables); **SSE stream** `GET /v1/runs/{id}/events/stream`
  with heartbeat + max duration (bounded)
- `POST /v1/runs/{id}/cancel` — cancellation (lease-fenced); disconnect semantics:
  cancel is explicit; a dropped client connection never cancels a run by itself
- `GET /v1/runs/{id}/suspended` — suspended-run inspection + recovery
  (lease takeover by operator; backend: `takeover_lease_gen`, recovery paths)
- `GET /v1/approvals`, `GET /v1/approvals/{id}` — inspection incl. exact binding
  (preconditions, args_sha256, preview); `POST /v1/approvals/{id}/decision` —
  **operator-privileged** approve/deny/cancel (backend: `ApprovalManager.decide`)
- `GET /v1/sources`, `GET /v1/sources/{id}`, `GET /v1/sources/{id}/excerpt` —
  run-scoped visibility via lease-fenced `ReadBinding` (backend: `SourceRegistry`)
- `GET /v1/documents/{approval_or_artifact_id}` — artifact download, operator/run-
  scoped, exact-byte, `Content-Disposition` + hash headers (backend: docgen
  provenance + sandbox read)
- `GET /v1/usage` — usage/quota/resource summary (backend: UsageTracker + quota
  tables + api_audit aggregates)

Not exposed (by design): arbitrary filesystem access, command execution, raw
credentials, unrestricted model/provider configuration (model choices are bounded
to the configured, policy-checked agents), MCP activation, admin endpoints.

## 3. D. Security architecture (proposal)

- **Binding**: loopback only by default (`127.0.0.1`, configurable port, refuse
  `0.0.0.0`/public by default). Remote deployment, TLS termination, multi-user
  hosting: separate future authorization.
- **Authentication**: bearer token minted at startup (or read from a 0600 file /
  env var), high-entropy, single trusted local operator model in v0.9.0 —
  documented limitation (run ids are NOT credentials; a shared process token is
  not multi-user isolation). Token delivery: `Authorization` header only — never
  URLs/logs/responses; hashed at rest; revocable by restart; expiry configurable.
- **Authorization**: two roles — `operator` (approvals, recovery, artifacts,
  capabilities, cancel) vs `client` (submit/observe own runs). Run ownership:
  a client may only read/cancel runs it owns; cross-run access denied
  (lease-fenced ReadBinding pattern). Approval decisions are operator-only and
  never auto-granted.
- **CSRF/CORS/DNS-rebinding**: token auth (no cookies) → CSRF largely moot; still
  enforce `Host` allowlist (127.0.0.1/localhost), `Origin` check when present,
  restrictive CORS (no wildcard with credentials), no wildcard CORS; DNS-rebinding
  blocked by Host validation on every request.
- **Limits**: request/response size caps, per-IP/per-token rate limits, bounded
  concurrency (one server process, small worker count), bounded SSE (duration,
  event count, heartbeat), idempotency via `Idempotency-Key` with durable
  dedup (reuse reservation patterns).
- **Errors/audit**: redacted, typed error envelopes (no stack traces, no secrets,
  no session ids); every mutating endpoint writes an audit row; logs never contain
  tokens/credentials/argument values.
- **Startup/shutdown**: config validation before bind; refuse to start if the
  token is missing/weak or the bind address is non-loopback without explicit
  override; graceful shutdown drains SSE, releases leases, closes the store.
- **API clients can never bypass** (G): model routing, tool policy, outbound
  authorization, durable budgets, approvals, MCP activation blocks, lease fencing —
  the server only calls the same gateway/manager/store paths the CLI uses.

## 4. E. Low-resource design

One server process, bounded concurrency (configurable, default small); sequential
agent execution remains supported (the orchestrator already supports it); optional
deps lazy (`api = ["fastapi==<pinned>", "uvicorn==<pinned>"]` extra; core imports
never touch them); idle cost ≈ one event loop + SQLite (no background pollers;
event streams are passive); SQLite reused; clients may run on a separate machine
from the inference host (loopback LAN deployment is future work). Future
lightweight/balanced/performance profiles are design requirements, not implemented.
**Measurable benchmarks to define at implementation time** (no invented numbers):
startup time to first health response, idle RSS after N minutes, peak RSS during one
run, CPU seconds per run, max concurrent SSE streams, request latency p50/p99 under
a fixed request mix.

## 5. F. Interface compatibility

Lightweight browser UI, Windows/Linux desktop clients, mobile-responsive web:
all served by the same REST+SSE contract. Task progress = run events (SSE preferred;
bounded polling fallback for constrained clients; WebSocket evaluated later only if
needed — simplest secure option first). Approval dialogs = operator endpoints.
Document attachments/downloads = artifact endpoints with exact-byte + hash. Future
persistent conversations = future milestone (no persistent memory now). Manual or
automatic agent selection: submit body field, validated against config.

## 6. G. Zero-cost guarantees

`ZERO_COST_RELEASE_LOCAL_PROVIDERS = ("ollama",)` unchanged and authoritative.
The API server adds no inference path of its own; all model calls still go through
the existing routing/gateway with the zero-cost gate. No paid consumption, no live
external API/MCP, no cloud inference via the API in v0.9.0.

## 7. H. Dependency and migration gate

- Proposed optional extra: `api = ["fastapi==<exact pin>", "uvicorn==<exact pin>"]`.
  Licenses (verified): FastAPI MIT (Pallets), Starlette BSD-3-Clause, Uvicorn
  BSD-3-Clause, Pydantic MIT (already a core dependency); Python ≥3.11 —
  compatible with 3.11/3.12/3.13. Exact pins + runtime check like the MCP SDK
  (R1 lesson: open ranges can admit advisory-affected transitives; FastAPI's own
  open `starlette>=…` range has drawn advisory discussions — we pin exact).
  Alternatives considered: Starlette alone (less validation ergonomics), Flask
  (sync, heavier for SSE), stdlib http.server (no ASGI/SSE ergonomics) — FastAPI+
  Uvicorn chosen per the M0-approved decision (one HTTP stack, REST+SSE).
- **Schema v13 suffices** — runs/approvals/tool_executions/api_*/sources tables
  already persist everything the endpoints read; no migration proposed. Idempotency
  keys can reuse the reservation pattern (existing tables) or a tiny additive
  table only if implementation proves a need (would require separate
  authorization).
- Security implications at implementation: advisory monitoring (OSV/GHSA) for
  fastapi/starlette/uvicorn, exact pins, loopback-only default, token handling as
  above. Nothing is installed in M6.

## 8. Acceptance criteria for a future M6 implementation

1. Core package imports and full test suite pass **without** the `api` extra
   (lazy import subprocess test).
2. All endpoints enforce token auth + role + run ownership; loopback-only default;
   Host/Origin validation; size/rate/concurrency limits; redacted errors; audit rows.
3. Idempotent submission (same key → same run, no duplicate execution); cancel is
   explicit and lease-fenced; suspended-run inspection/recovery works across
   processes (CLI parity).
4. Approval decision endpoint is operator-only and consumes through the existing
   atomic path; approval never overrides DENIED.
5. SSE streams bounded; disconnect never cancels a run silently.
6. Artifact download is run/operator-scoped, exact-byte, hash-verified.
7. Zero-cost gate regression tests pass; no new paid path; MCP stays blocked.
8. Full pytest + ruff + compileall + demos + 4-platform CI on exact HEAD, with
   the added API tests; warnings/skips reported, none suppressed.

## 9. Implementation milestones (future)

M6-impl-1: packaging extra + app factory skeleton (no routes), loopback bind,
token auth, health/capabilities. M6-impl-2: runs submit/status/events(SSE)/cancel.
M6-impl-3: approvals + suspended runs + recovery. M6-impl-4: sources/documents/
usage endpoints + audit. M6-impl-5: hardening pass (limits, CORS/Host, redaction),
benchmarks, docs. M7 then covers CLI/demos/docs; M8 final audit + v0.9.0 release.

## 10. M5 residual audit — confirmed findings fixed in this commit

- **Approval ↔ exact execution binding + single physical dispatch**: the
  verifier now also matches the exact `execution_id` (gateway-set on the ctx),
  and a new atomic CAS (`ledger_mark_dispatched`: `started` → `mcp_dispatched`,
  bound to (execution_id, approval_id)) lets exactly ONE dispatch win; repeated
  or concurrent dispatch attempts for one execution fail closed
  (`tests/test_mcp_m6.py`: exact-execution binding, repeated+concurrent denial,
  fixture call count stays 1). No schema change.
- **Locator PII/credential redaction**: `_SENSITIVE_PARAM` now also covers
  `mailto|email` (Crossref polite-pool address was persistable before);
  failing-first test asserts token/api_key/mailto values never reach the stored
  locator.
- **Offline fixtures cannot be mislabeled**: API provenance now records
  `offline_loopback_fixture: true` when the transport is a loopback fixture
  (production config cannot create loopback rules); trusted-runtime origins
  still cannot mint `offline_fixture` sources (regression-tested).
- **Crash window retrieval→registration**: verified fail-closed — if
  registration crashes, the call errors, no source row is written, and the
  physical request is still durably audited (test locked in).
- Duplicate registrations keep distinct source ids (dedup never merges
  authorization boundaries); cross-run visibility denied (tested).
- Policy revalidation + lease fencing at the physical dispatch boundary:
  re-verified (`_check_lease` + decision re-check under the rebind lock in
  `call_tool`); approval waits hold no semaphore (M5 test); exception chains
  carry no secrets (M5 fix + chain-walking test).
- Financial/activation restrictions intact: full regression suite green.

## 11. Files changed in this M6-planning commit

- `src/geosgan_hive/checkpoints.py` — `ledger_mark_dispatched` (CAS, no schema change)
- `src/geosgan_hive/tool_gateway.py` — `ToolExecutionContext.execution_id`, set
  by the gateway on both entry points
- `src/geosgan_hive/mcp_tools.py` — verifier exact-execution binding,
  `make_mcp_dispatch_marker`, adapter forwards execution_id
- `src/geosgan_hive/mcp_client.py` — `dispatch_marker` kwarg, `call_tool(execution_id=…)`,
  single-dispatch CAS before physical dispatch
- `src/geosgan_hive/sources.py` — `mailto|email` redacted in locators
- `src/geosgan_hive/api_adapters.py` — `offline_loopback_fixture` provenance flag
- `src/geosgan_hive/__init__.py` — export `make_mcp_dispatch_marker`
- `tests/test_mcp_m6.py` (new, 5 residual-audit tests); `tests/test_mcp_m3.py`,
  `tests/test_mcp_m4.py` — wire the dispatch marker
- `docs/mcp-api-engine-m6.md` (this file)
