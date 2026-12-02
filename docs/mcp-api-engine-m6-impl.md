# GEOSGAN HIVE v0.9.0 — M6 Implementation Report: Secure Application API

Implements `docs/mcp-api-engine-m6.md` (the approved architecture). The server is
a thin `/v1` facade over the EXISTING engines — no parallel supervisor, execution
engine, authorization engine, approval manager or persistence system:
`CheckpointStore`, `build_tool_gateway`/`ToolPolicy`, `ApprovalManager`,
`SourceRegistry`, `UsageTracker`, `build_team`/`Supervisor`.

**Zero-cost**: `ZERO_COST_RELEASE_LOCAL_PROVIDERS = ("ollama",)` unchanged; API
clients cannot bypass routing, tool policy, outbound authorization, durable
budgets, approvals, MCP activation blocks or lease fencing — the server only
calls the same engine paths the CLI uses. No paid consumption, no live external
API/MCP, no cloud inference, no arbitrary executable activation. All tests use
loopback/in-process fixtures and scripted FakeLLM.

## 1. Dependency gate (B)

- Optional extra `api = ["fastapi==0.165.0", "uvicorn==0.55.0"]` (exact pins,
  R1 pattern); runtime check `app.check_api_deps()` requires EXACT versions AND
  importability — fail closed otherwise. CI installs `.[dev,docs,mcp,api]`.
- Advisory check (OSV api.osv.dev per-version query, 2026-12): **fastapi 0.165.0,
  uvicorn 0.55.0, starlette 1.10.0 → 0 known vulnerabilities**. Clears Starlette
  GHSA-86qp-5c8j-p5mr / CVE-2026-48710 (BadHost Host-header bypass, fixed 1.0.1)
  and GHSA-82w8-qh3p-5jfq / CVE-2026-54283 (form DoS, fixed 1.3.1); HIVE also
  enforces its own strict Host allowlist independently.
- Licenses: fastapi MIT, starlette BSD-3-Clause, uvicorn BSD-3-Clause; all
  require Python ≥3.11 (project supports 3.11–3.13). Transitives: pydantic (MIT,
  already core), anyio (MIT, already present), typing-extensions, annotated-doc,
  typing-inspection, opentelemetry-api, click, h11 — minimal uvicorn (no
  httptools/uvloop/websockets; no `[standard]`).
- Lazy: `import geosgan_hive` never imports fastapi/uvicorn (asserted in tests
  and by subprocess); without the extra, `create_app`/`serve` raise
  `ApiExtraMissingError` (fail closed) and the core works unchanged.

## 2. Endpoint contracts (D) — all under `/v1`, strict models (extra=forbid)

| Endpoint | Auth | Notes |
|---|---|---|
| `GET /v1/health` | none | `{"status":"ok"}` only |
| `GET /v1/ready` | any token | schema version, ready flag |
| `GET /v1/capabilities` | any token | agents/models/tools/apis/mcp state/zero-cost; never credentials |
| `POST /v1/runs` | any token | idempotent (`Idempotency-Key` header→body key bound to identity + canonical body digest); 202 + run_id; 409 on key reuse with different payload |
| `GET /v1/runs` | any token | clients see only OWN runs |
| `GET /v1/runs/{id}` | owner/operator | full public run view |
| `GET /v1/runs/{id}/events?after&limit` | owner/operator | bounded durable events (run state, tool executions, approvals) |
| `GET /v1/runs/{id}/events/stream` | owner/operator | bounded SSE: stream cap, max duration, event caps, heartbeat; reconnect via `after` |
| `POST /v1/runs/{id}/cancel` | owner/operator | explicit only; disconnect never cancels/restarts/duplicates |
| `GET /v1/runs/suspended` | operator | suspended-run inspection |
| `POST /v1/runs/{id}/recover` | operator | existing `takeover_lease_gen` lease takeover |
| `GET /v1/approvals[?run_id&status]` | operator (or owner for run-scoped) | redacted view (hashes/ids, no raw preconditions) |
| `GET /v1/approvals/{id}` | operator/owner | same |
| `POST /v1/approvals/{id}/decision` | operator only | existing `ApprovalManager.decide`; 409 on replay; approval never overrides DENIED |
| `GET /v1/sources[?run_id]` | owner/operator | run-scoped visibility; offline-loopback flag surfaced |
| `GET /v1/sources/{id}` | owner/operator | metadata + citation string (loopback marker included) |
| `GET /v1/sources/{id}/excerpt?max_chars` | owner/operator | bounded excerpt, integrity-marked |
| `GET /v1/sources/{id}/download` | owner/operator | workspace-stored artifacts only; sandbox safe-read (traversal/symlink rejected), sha256 exact-byte verified, `application/octet-stream` + attachment + nosniff |
| `GET /v1/usage[?run_id]` | operator (or owner) | usage-by-agent + run counters |

Unknown fields → 422 (redacted, no payload echo); unknown paths → 404; unknown
agent → 422. No filesystem/command/credential/provider-config endpoints exist.

## 3. Security implementation (E/F/G/H)

- Loopback-only: `ApiServerConfig.host` must be a literal loopback IP; anything
  else (0.0.0.0, LAN, hostname) is rejected at config validation. No remote
  hosting in this release.
- Auth: bearer tokens only via `Authorization` header (query-string credentials
  never accepted — tested); min length enforced at startup (fail closed);
  only sha256 digests persisted (`meta` table) and used as identity; raw tokens
  never logged or returned. Roles: operator (full) vs client (own runs only).
  Rotation/revocation/restart: tokens are re-read from env at each startup;
  a restart with changed env rotates; the running process keeps its in-memory
  set (documented).
- Object-level auth: every run/approval/source/artifact endpoint checks durable
  ownership (`runowner:` meta) or operator role; cross-run access → 404 (no
  existence leak). Run ids are identifiers, not credentials.
- HTTP: strict Host allowlist (421) — independent BadHost-class mitigation;
  Origin allowlist (403), no wildcard origins, no credentials via CORS; body cap
  enforced on Content-Length AND mid-stream before parsing (413); response/event
  caps; per-identity token-bucket rate limit (429); bounded concurrency
  (worker pool + pending semaphore); redacted typed error envelope everywhere
  (validation errors never echo input); security headers (nosniff, DENY, no-
  store); safe download headers; graceful shutdown via lifespan (drain workers).
  Forwarded headers / proxies never trusted.
- Idempotency: durable via schema v13 `meta` table (`idem:<identity>:<key>`),
  atomic under the store lock: created / replay (same run returned) /
  conflict (409). Concurrent duplicates tested (exactly one run). Survives
  restarts (same meta store). **No schema migration was needed.**
- Events/SSE: no per-client unbounded queues — events are pure SQLite reads
  with `after` cursor; streams bounded (count, duration, events, heartbeat);
  no background pollers; disconnect cleanup via `finally` release. No WebSocket.
- Artifacts: only registered workspace-stored sources of owned runs;
  `sandbox.open_read` rejects traversal/symlinks (register-time AND read-time);
  sha256 exact-byte verification; staging/unpublished/metadata-only → 409/404.

## 4. Resource measurements (I) — sandbox environment

Environment: Python 3.12.14, 5 CPUs, Linux 6.18.62 x86_64 (container), this repo
at the M6 HEAD. FakeLLM measurements are NOT real-model performance.

| Metric | Value |
|---|---|
| Core import (best of 3 subprocess) | 1.132 s |
| App build (`create_app`) | 0.131 s |
| Uvicorn server start (loopback) | 0.083 s |
| Idle RSS after start / after 1 s | 72,824 KB / 72,824 KB |
| Idle CPU over 3 s | 0.0 % |
| Latency p50 / p99 (health+ready pair, 200 pairs) | 2.23 ms / 4.94 ms |
| Scripted offline run via API (FakeLLM) wall | 0.062 s |
| Peak RSS during that run | 81,592 KB |
| SSE on completed run (terminates immediately) | 0.003 s |
| Import overhead of the api extra vs core | same order (~1.0–1.35 s incl. pin check); fastapi/starlette only loaded when the app is built |

Design: one process, `max_concurrent_runs` workers (default 2) + bounded pending
queue, sequential execution supported, no persistent connections or background
workers, lazy extras, SQLite reused, bounded buffering. Lightweight/balanced/
performance profiles remain future requirements (not implemented, no invented
hardware minimums).

## 5. Verification evidence (K)

- `tests/test_app_api.py`: **20 tests** — auth (query-string/wrong/missing
  token), privilege escalation, cross-run isolation, Host/Origin attacks,
  oversized/malformed/unknown requests, idempotent + concurrent duplicate
  submission, e2e FakeLLM run + events + SSE, cancel, approvals
  (operator-only, no replay, redaction), sources/citations/artifact download +
  traversal/symlink, SSE stream cap, rate limit, capabilities/zero-cost surface,
  non-loopback bind rejection, weak-token refusal, digest-only token
  persistence, missing-extra fail-closed (subprocess), exact pin check, and a
  REAL uvicorn loopback socket e2e (urllib client).
- New offline demo `examples/demo_app_api.py` (16th demo) — full API flow over a
  real loopback socket with FakeLLM: health/ready/capabilities/Host-421/
  submit/idempotent-replay/status/events/usage/privilege — prints DEMO OK.
- Full suite / ruff / compileall / all 16 demos / socket-denied import /
  mcp-blocked import / secrets scan: see delivery report. CI: 4 jobs on exact
  HEAD.
- Core-only compatibility: subprocess test proves core imports and works with
  fastapi blocked, and `create_app` fails closed.

## 6. Remaining limitations

- Single trusted local operator model: one operator token + client tokens; true
  multi-user isolation, TLS termination and remote hosting are future,
  separately authorized work.
- Token rotation is restart-based (documented); no in-process revocation API.
- Events are durable-but-coarse (run state, tool ledger, approvals); live
  step-level streaming is bounded polling/SSE of those records.
- Artifact download covers registered workspace-stored sources only.
- No persistent conversations, no GUI, no WebSocket, no production MCP.
- Schema v13 sufficed (meta table for idempotency/ownership/token digests);
  no migration was required or made.
