# GEOSGAN HIVE v0.9.0 — M5: External API Integration and Consolidation

Milestone M5. **Roadmap reconciliation**: the M0 roadmap originally placed the
external-API engine at M3; the M3 authorization redefined that slot as the MCP
gateway integration and explicitly deferred the external-API engine. M5 fills
exactly that deferred slot — no blocking conflict.

Builds on M1–M4 (`docs/mcp-api-engine-m1.md` … `-m4.md`). **No parallel HTTP /
authorization / approval / execution engine**: everything reuses `SecureHttpClient`,
`ApiSession`, `OutboundAuthorizer`, the existing API registry/adapters,
`ToolGateway`/`ToolPolicy`, durable request+byte budgets and the source registry.

**Status**: existing providers only (Wikimedia, Crossref, GitHub, World Bank,
Open-Meteo); no new providers; SearXNG stays unregistered; no live external
requests in tests (loopback fixtures only); no version bump; **schema v13
unchanged**; no new runtime dependencies; production MCP dispatch still blocked.

## 1. A. M4 residual audit — findings (failing-first where confirmed)

1. **Exception-chain secret leak (confirmed defect, fixed).** The M4 fix removed
   the offending value from the `McpArgsError` message, but the raw
   `jsonschema.ValidationError` remained chained (`__cause__`/`__context__`) and
   its `str()` embeds the full instance value. Fix: the error is now raised
   OUTSIDE the `except` block with no chaining at all — only the failing
   validator keyword is reported. Tests: `test_m5_no_secret_in_exception_chain_ledger_or_audit`
   (walks the full chain, ledger, audit), plus `test_m4_args_error_never_contains_argument_values`.
2. **Verifier replay gap (confirmed defect, fixed).** `make_mcp_approval_verifier`
   required only a CONSUMED approval matching the binding — after the ledger
   execution completed, the same approval still verified (could authorize a
   repeated physical call). Fix: the verifier now additionally requires the
   approval to be linked to an ACTIVE ledger row (`status` `started`/`reserved`)
   via `ledger_list`. Tests: `test_m5_verifier_rejects_replay_after_ledger_completion`,
   `test_m5_verifier_rejects_consumed_approval_without_ledger`, and the M4
   substitution test updated (genuine binding verifies only while active).
3. **Policy change during the approval wait** is honored: the gateway revalidates
   `policy.allows` after the operator decision and before consumption — a policy
   swap mid-wait rejects the call, consumes nothing, dispatches nothing
   (`test_m5_policy_change_during_approval_wait_blocks`).
4. **Approval waits do not occupy execution slots**: the tool semaphore is
   acquired only in `_run_sync` (after approval); a concurrent read-only call
   completes while a mutation waits on approval with
   `max_concurrent_tool_executions=1` (`test_m5_approval_wait_does_not_hold_tool_semaphore`).
5. **Lease fencing immediately before dispatch**: `_check_lease` in
   `call_tool` (owner+generation against the store) plus gateway lease
   revalidation — M4 tests cover lease loss after approval.
6. **Capability invalidation during dispatch**: the rebind lock (M4) is held
   across the whole dispatch; `test_m4_rebind_lock_serializes_whole_dispatch`
   proves a mid-flight capability removal is only observed after the in-flight
   call completes, then fails closed.
7. **Crash recovery / uncertain effects**: M4 matrix (before approval / after
   approval before dispatch / during execution / after effect before completion)
   — no auto-replay, single-use consumption, duplicate execution ids refused.
8. **Load-sensitive stdio test — root cause determined (fixture race, not a
   production defect)**: the SDK wraps each request's response wait in
   `anyio.fail_after(op_timeout)`; under CPU oversubscription (>100%, reproduced
   with 6 burners on 5 cores) the fixture subprocess's response is delayed past
   the bound and the test fails with the bounded timeout firing — which is the
   CORRECT fail-closed production behavior. Mitigation (test-only): the stdio
   tests now use a bounded 180 s test-only `op_timeout` (production default
   unchanged, 60 s). Verified: 4/4 passes under heavy load (4 burners), 3/3 in
   the earlier repro the flake appeared only at >100% oversubscription.

No critical or high-severity defect remained unresolved within scope.

## 2. B/C. External API consolidation and capability contracts (audit result)

The existing infrastructure already provides the operator-controlled contracts;
M5 audited them and added the one missing piece (provenance, §3):

- **Provider/endpoint identity**: `ApiProviderConfig`/`ApiEndpointConfig`
  (`agent_config.py`), `extra="forbid"`, duplicate ids rejected, HTTPS-only,
  no loopback/private literal hosts in production config (loopback exists only
  at the transport layer for fixtures), `auth_env` names the ONLY credential
  env var, sent as `Authorization: Bearer` to that endpoint only.
- **Operations**: per-provider `allowed_operations` + `outbound_policy`
  (disabled | approval_required | authorized); unknown operations/ endpoints
  denied before any request (tested).
- **Input validation**: strict pydantic input models (`extra="forbid"`) per
  operation; path segments charset-validated; transport enforces segment-aware
  prefix matching and rejects traversal (existing tests).
- **Response limits**: wire/header/decompression caps, content-type and size
  bounds, bounded normalization, malformed JSON fails closed, oversized
  responses rejected (M5 test).
- **Side-effect classification**: all five providers are read-only
  (`SideEffect.READ_ONLY`); mutations would require the durable approval path.
- **Cost eligibility**: `billing` is an OPERATOR ATTESTATION
  (`public_api_no_charge` | `local_inference`); `unknown` is rejected AT CONFIG
  LOAD (fail closed); an HTTP 200 or a missing API key is never treated as free;
  `non_commercial_attestation` required for Open-Meteo (provider restriction
  preserved). Local budgets never guarantee provider-side charges (documented).
- **Per-agent permissions**: the same `ToolPolicy` deny-by-default; cross-agent
  violations denied before any request (M5 tests).
- **Outbound authorization / budgets**: `OutboundAuthorizer` + `ApiSession` with
  durable lease-fenced reservations (`reserve_api_request`, increment-only),
  revalidation immediately before dispatch, single-use approval consumption,
  bounded retries (429/503 with new reservations), cancellation and deadlines.
- **Provenance/privacy**: see §3.
- Consolidation: all five providers follow the single `ApiToolAdapter` pattern
  (`provider`/`endpoint_id`/`operation_id` + `build_request`/`normalize`);
  `register_api_tools` is the single registration path (default: nothing
  registered; unknown providers and SearXNG fail closed). No code duplication
  needed removal; backward compatibility preserved (new params are optional,
  default off).

## 3. E. New in M5: durable API provenance (the one new improvement)

`ApiToolAdapter` now accepts `source_registry`; `register_api_tools` and all five
provider builders forward it; `build_tool_gateway` wires `SourceRegistry(store)`.
Every successful run-bound API call registers an `api_response` source with a
lease-fenced trusted origin — **metadata-only by design**: locator (allowlisted
rule + path + canonical query), `raw_sha256`/`content_sha256`, and structured
provenance (http status, wire bytes, pinned peer, endpoint/operation ids, tool,
canonical request digest). Raw response bytes are NEVER persisted. The tool
output gains `source_id` + `citation` (provenance, not factual verification).
Registration is skipped (not failed) for non-run-bound calls; run-bound
registration failures fail closed.

## 4. E. Offline agent integration (tests/test_mcp_m5.py, 10 tests)

- Real orchestration (`build_team` + scripted `FakeLLM`): the researcher
  discovers only `wikimedia_search`, calls it through the shared ToolGateway
  against the loopback fixture, receives a bounded/sanitized result with a
  `src_…` provenance id (persisted, metadata-only); the intern is denied;
  the supervisor finishes the collaboration; ledger + source rows persisted.
- Direct gateway: provenance registration asserted (source row, hashes, no raw
  bytes in DB, audit + ledger rows).
- Quota exhaustion (per_run_requests=2): third call blocked, no physical request.
- Unauthorized agent: denied, zero HTTP hits.
- Adversarial: endpoint substitution, unknown operation, `billing: unknown`
  rejected at config load, `outbound_policy: disabled` denied at request time,
  invalid args (extra key) rejected, oversized response fails at the wire cap,
  credential sent only to its endpoint and never persisted (audit/ledger/output).

## 5. D. Security and financial guarantees (preserved)

Destination pinning + TLS hostname/SNI verification, SSRF/DNS-rebinding
prevention (private-address rejection, peer re-verification), redirect/proxy
rejection, durable request+byte accounting, bounded retries/concurrency/
deadlines, lease fencing, current-policy revalidation, credential redaction,
untrusted response handling, no automatic replay of uncertain effects — all
unchanged and regression-tested.
`ZERO_COST_RELEASE_LOCAL_PROVIDERS = ("ollama",)` unchanged and authoritative;
public API access ≠ free-tier proof; operator attestations are declarations, not
verified evidence. No live external API or MCP requests were made in M5.

## 6. F. Low-resource operation

No new persistent connections, background workers or polling loops; API calls
are one-shot requests through the existing bounded client; sequential execution
preserved; response buffering bounded by wire/decompression caps; optional deps
lazy (`mcp` SDK not imported unless MCP tools are used — subprocess-tested in
M4); SQLite infrastructure reused (schema v13); provenance records are
metadata-only (hashes + locator), so durable storage stays small. Resource
notes documented here; GUI profiles / hardware detection remain out of scope.

## 7. G. Verification

- Full suite: **1136 passed, 1 skipped, 16 warnings** (1126 + 10 new; skip =
  sandbox IPv6; warnings = pre-existing 15 TypedDict + 1 intentional fixture,
  none suppressed).
- `ruff check .` clean; `compileall` clean; 15/15 demos OK; socket-denied import
  OK; `mcp`-blocked import fail-closed OK; secrets scan = intentional fakes only.
- Stdio flake: root-caused (see §1.8) and mitigated test-only; 4/4 under heavy load.
- CI: four jobs on the exact final HEAD — see the delivery report.

## 8. Limitations

- API provider coverage is unchanged (five read-only providers); no new providers.
- API provenance is metadata-only (hashes + locator); source excerpts of API
  bodies are intentionally not stored.
- Approval-required / mutating API operations are not enabled in this release;
  the durable approval path exists (M4) but no mutating API tool is registered.
- Real external API connectivity is NOT claimed; offline fixtures only.
- Production MCP dispatch and arbitrary stdio remain blocked.

## 9. Files changed in M5

- `src/geosgan_hive/mcp_args.py` — no exception chaining on validation errors
- `src/geosgan_hive/mcp_tools.py` — verifier requires an ACTIVE ledger row
- `src/geosgan_hive/api_adapters.py` — `source_registry` provenance registration
  (metadata-only) on `ApiToolAdapter` + all 5 builders + `register_api_tools`
- `src/geosgan_hive/tool_factory.py` — wire `SourceRegistry(store)`
- `tests/test_mcp_m5.py` (new, 10 tests); `tests/test_mcp_m2.py` (stdio tests:
  bounded 180 s test-only op timeout); `tests/test_mcp_m4.py` (verifier
  active-execution positive case)
- `docs/mcp-api-engine-m5.md` (this file)
