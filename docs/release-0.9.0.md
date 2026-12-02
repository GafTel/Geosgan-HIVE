# GEOSGAN HIVE v0.9.0 — Release Candidate Notes

Branch `feat/mcp-api-engine`. **Not published**: no tag, no PR, no package
upload. main stays at v0.8.0 (`6b86c5dc…`) until separately authorized.

## Capability status (implemented / experimental / disabled / future)

- **Implemented**: core multi-agent engine; Web & Document Engine (v0.8.0);
  external read-only APIs (Wikimedia, Crossref, GitHub, World Bank, Open-Meteo)
  with durable metadata-only provenance; **local application API `/v1`**
  (loopback only, bearer auth, roles, run ownership, idempotency, cancel,
  bounded SSE, sources/artifacts/usage, operator approvals UI endpoints).
- **Experimental**: MCP client/gateway (`mcp` extra, `mcp==1.30.0`).
- **Disabled by default / blocked**: production MCP dispatch, arbitrary stdio
  activation, SearXNG, all non-local cloud inference, public API docs
  (`allow_docs=false`), remote/public hosting, GUI, persistent conversations,
  WebSocket transport, multi-user/remote auth.
- **Future** (documented only): remote deployment + TLS termination, true
  multi-user tokens, lightweight/balanced/performance profiles, persistent
  memory, WebSocket events.

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"          # core + tests (works fully offline)
pip install -e ".[docs]"         # optional: local document libraries
pip install -e ".[mcp]"          # optional: experimental MCP client (mcp==1.30.0)
pip install -e ".[api]"          # optional: local application API (fastapi==0.165.0, uvicorn==0.55.0)
```

Minimal path for older Linux machines: core only (`pip install .`), no extras;
run the offline demos (`python examples/demo_*.py`, 16 demos, no keys, no
network beyond loopback). Optional extras are lazy: without them the core
imports and runs unchanged (subprocess-tested fail-closed).

## Running the local application API

```python
from geosgan_hive.app import create_app, serve   # needs the `api` extra
import os
os.environ["HIVE_API_OPERATOR_TOKEN"] = "<>=32 random chars>"   # operator
os.environ["HIVE_API_CLIENT_TOKEN"]   = "<>=32 random chars>"   # client (own runs only)
# serve(runtime) binds 127.0.0.1 only; non-loopback is rejected at config time
```

- Tokens: generate with `python -c "import secrets; print(secrets.token_urlsafe(48))"`;
  pass ONLY via env vars / `Authorization: Bearer` headers; never in URLs,
  logs, or the store (only sha256 digests are persisted). Minimum length 32
  enforced at startup (fail closed). Rotation/revocation = change the env var
  and restart the process.
- Endpoints: `GET /v1/health` (open), everything else bearer-authenticated;
  `/v1/ready`, `/v1/capabilities`, `POST /v1/runs` (+ `Idempotency-Key` in body),
  `GET /v1/runs[/{id}]`, `GET /v1/runs/{id}/events` (+ `/events/stream` bounded
  SSE), `POST /v1/runs/{id}/cancel`, `GET /v1/runs/suspended`,
  `POST /v1/runs/{id}/recover` (operator), `/v1/approvals*` (decisions
  operator-only), `/v1/sources*` (run-scoped, citations, excerpt, sha256-
  verified download), `GET /v1/usage`. Strict models; unknown fields/ops
  rejected; errors are typed and redacted.
- Limits (defaults): body 256 KiB (enforced before parsing, incl. chunked),
  120 req/min per identity, 2 concurrent + 16 queued runs, 8 SSE streams,
  300 s stream duration, 64 MiB artifact cap.

## Windows restrictions

The POSIX filesystem sandbox (fd re-verification via `/proc/self/fd`) is
unavailable on Windows, so file operations FAIL CLOSED there: document
parse/write staging and artifact downloads are refused (tests assert the
fail-closed path). Parser-worker isolation likewise fails closed. Everything
else (API, MCP HTTP fixtures, approvals, budgets) works; 131 Windows CI skips
are documented platform skips.

## Dependency evidence (2026-12, exact pins)

- `mcp==1.30.0` (MIT): OSV 0 vulns at pin; GHSA list reviewed (clears
  CVE-2025-53366, CVE-2025-66416, CVE-2026-115563, CVE-2026-59951, …).
- `fastapi==0.165.0` (MIT), `uvicorn==0.55.0` (BSD-3-Clause, minimal: click+h11
  only), `starlette==1.10.0` (BSD-3-Clause): OSV per-version query 0 vulns;
  clears Starlette CVE-2026-48710 (BadHost, fixed 1.0.1) and CVE-2026-54283
  (fixed 1.3.1). HIVE additionally enforces its own strict Host allowlist.
- All 20 pinned v0.9.0 packages (incl. transitives annotated-doc, click, h11,
  typing-inspection, opentelemetry-api, httpx, httpx-sse, jsonschema,
  pydantic-settings, pyjwt, python-multipart, sse-starlette, anyio, idna,
  sniffio, typing-extensions): **OSV 0 known vulnerabilities each**; GHSA list
  cross-checked. Advisory absence is not claimed from a single database.
- Reproducible install: exact pins in `[project.optional-dependencies]` +
  runtime pin checks (`mcp_client.check_sdk`, `app.check_api_deps`);
  CI installs `.[dev,docs,mcp,api]`.

## Resource gate (methodology + environment)

Environment: Python 3.12.14, 5 CPUs, Linux 6.18.62 x86_64 container, repo HEAD.
Methodology: subprocess import timing (best of 3); in-process uvicorn on
loopback; `/proc` RSS and CPU sampling; 5 sequential scripted (FakeLLM) runs
through the API; cancel + SSE + shutdown checks. **FakeLLM numbers are not
real-model performance.**

| Metric | M6 | M7 (repeated) |
|---|---|---|
| Core import (best of 3) | 1.132 s | 1.103 s |
| API server start | 0.083 s | 0.082 s |
| Idle RSS | 72.8 MB | 72.5 MB |
| Idle CPU (3 s) | 0.0 % | 0.0 % |
| Run wall each (FakeLLM, via API) | 0.062 s | 0.060–0.133 s ×5 |
| RSS after each of 5 runs | 81.6 MB peak | 81.24→81.27 MB (**+28 KB total**, no meaningful growth) |
| Cancel → state / workers after | cancelled | cancelled / 0 active workers |
| Bounded SSE stream | 3 ms (terminal) | 0.21 s (2 s cap hit on live run) |
| Streams open after shutdown | 0 | 0 |

No regressions. No hardware minimums imposed.

## Security audit summary (M7)

A: duplicate Authorization headers rejected (401); chunked/missing-CL bodies
capped pre-parse (413); rate limiter bounded (map cap 4096); errors/logs/chains
redacted (server logs print exception type names only); non-loopback bind
rejected; forwarded headers never trusted; uvicorn started with workers=1,
reload off, loopback host. B: idempotency durable via schema-v13 meta
(atomic claim; replay/conflict; identity-bound; restart-durable; records
retained — never silently deleted); crash between claim and run creation
safely re-enqueues on replay; queued-run cancellation durable via marker;
cancel/suspend/recover/shutdown tested; no auto-replay of uncertain effects.
C: no config/API/agent/approval path can activate production MCP (tested:
`mcp.enabled=true` still yields zero `mcp_` tools in the production catalog).
D: provider contracts, pinning, TLS, SSRF, budgets, redaction, provenance
regression-green. E: SSE bounded under disconnect/cap; artifact tamper → 409
integrity fail-closed; traversal/symlink rejected; Windows fail-closed
preserved. F: see dependency evidence. G: see resource gate. H: zero-cost gate
tested through the API.

## Durable metadata growth, retention and exhaustion (M7 final gate)

Schema v13 `meta` rows used by the application API: `idem:<identity>:<key>`
(idempotency, ~200 B each), `runowner:<run_id>`, `cancelreq:<run_id>`,
`apitoken:<sha256>`. Growth is linear in submissions/runs and tiny; **idempotency
records are NEVER auto-deleted** (deletion could permit unsafe duplicate
execution — tested that they survive completion and restart). `cancelreq`
markers only suppress execution and are meaningless once the run is terminal.
SQLite bounds the store; there is no separate exhaustion mode — a full disk
fails closed on write (SQLite error → 500 redacted, no partial state, because
each write is one transaction). No schema migration was needed or made.

## Dependency reproducibility limitations (M7 final gate)

Direct dependencies are exact-pinned (`mcp==1.30.0`, `fastapi==0.165.0`,
`uvicorn==0.55.0`) and runtime-verified, and the security-sensitive transitive
`starlette` is additionally pin-checked at runtime (`1.10.0`). This is NOT a
complete lockfile: other transitives (pydantic, anyio, httpx, click, h11, …)
resolve within upstream ranges at install time. Mitigation: OSV per-version
checks were clean at the tested resolution, CI installs the same extras on
every run, and the runtime pin checks fail closed on the security-critical
packages. A full lockfile (e.g. `uv lock` / `pip freeze` committed per
release) is future work.

## Remaining risks / limitations

Single trusted local operator model (restart-based token rotation); coarse
durable events (no live step stream); artifact download covers registered
workspace sources only; experimental MCP has no process isolation claim and no
exactly-once external effects; provenance ≠ factual verification; offline
fixtures are labeled, not real retrievals.

## Offline demonstrations

`python examples/demo_*.py` — 16 demos, no API keys, loopback only, including
`demo_app_api.py` (end-to-end `/v1` flow with scripted fake LLMs).
