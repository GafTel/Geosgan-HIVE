# Core security threat model

The trusted boundary comprises the local OS account, orchestrator, SQLite
repository, tool gateway and loopback API. Model output, external data and
stored conversation content are untrusted. A compromised host account or
arbitrary code already running inside the trusted process is outside this
boundary.

| Priority | Threat and impact | Existing control and residual risk |
| --- | --- | --- |
| P0 | A model requests a paid provider, retries excessively or races reservations | The zero-cost gate restricts default inference to approved loopback Ollama and uses durable quota reservations. Keep provider qualification fail-closed. |
| P0 | A client crosses project or run boundaries, or a stale worker commits | Trusted actor binding, membership checks and SQLite revision or lease fencing. Conversation turns verify the active owner and lease, and cancellation fences late replies. Membership changes during a turn and crash recovery still need end-to-end coverage. |
| P1 | Document, webpage, tool output or stored message induces unauthorized actions | Untrusted framing, structured inputs, tool allowlists and independent approvals. Framing is defense in depth and models can still follow misleading data. |
| P1 | Filesystem writes, credential theft or data exfiltration | Tool authorization, bounded staging, Linux fd verification and allowlisted outbound transport. Local state and backups may contain plaintext. |
| P1 | A compromised parser or dependency gains execution | Pinned dependency resolution and resource-limited parser workers. Those workers do not supply a complete OS sandbox. Production MCP dispatch remains disabled. |
| P1 | Resource exhaustion through queues, parser inputs or historical context | Trusted caps at the API, tool and model boundaries. Continue stress testing with host resource limits. |

Evaluate Linux namespace isolation with Bubblewrap first for future parser
containment. Measure startup cost, check namespace availability, and test
read-only mounts and network denial before enabling it. Seccomp and Landlock
can narrow supported Linux deployments. AppArmor depends on host policy.
Rootless containers trade portability and setup cost for a stronger deployment
boundary. Keep high-risk capabilities disabled on platforms where their
required isolation cannot be verified.

For a future Android or GrapheneOS client, evaluate the app sandbox, Android
Keystore and scoped storage independently. Keep the core offline-capable and
separate. Battery, memory and local inference performance require device
measurements before making compatibility claims.

## Verification and release gates

| Boundary | Regression evidence | Remaining validation |
| --- | --- | --- |
| Provider selection, quota and fallback | `test_cloud_gate_prod.py`, `test_quota_engine.py`, `test_routing_gate.py` | A default conversation turn uses the real gateway and a mocked final transport. It creates a zero-cost reservation bound to the exact Ollama request before dispatch. Real provider behavior needs separate authorized evidence. |
| Stored or indirect prompt injection | `test_memory_m5.py`, `test_web_retrieval.py`, `test_parser_isolation.py` | Verify each new ingestion route and confirm model text cannot alter tool or provider grants. |
| API identity and run lifecycle | `test_memory_api.py`, `test_app_api.py`, `test_run_admission.py` | API tests cover replay, cross-owner denial, and late responses after cancellation. Independently validate process interruption and cross-platform behavior. |
| File and external access | `test_sandbox.py`, `test_tool_gateway.py`, `test_outbound.py` | Verify platform capability checks before expanding tool availability. |
| Retention and sensitive content | `test_memory_m2.py`, `test_memory_m7.py` | Forgetting removes live content, free-text provenance and source pointers. Consolidation edits preserve lineage and inherited expiry. Schema 16 redacts dependent reviewed copies transactionally and rejects cross-scope lineage. Previously untraceable copies and backups remain separate. |

Existing security events record bounded identifiers and reason codes. SQLite
audit rows can be modified by a compromised trusted host account. Evaluate
tamper-evident logging only for deployments that have an independently
protected integrity anchor, a retention policy and a concrete audit need.

## Linux isolation probe

A controlled Bubblewrap probe used a fresh user and network namespace and
mounted only a read-only system tree. The child could not see a synthetic host
file, write under the bound tree, or connect to a synthetic host loopback
listener. The ordinary task sandbox denied the netlink creation needed by
Bubblewrap. The managed test execution path allowed it. This difference
requires a deployment capability check before enabling any worker feature
that relies on these namespaces.

The host reported a seccomp filter. A read-only Landlock ABI probe returned
ENOSYS on this execution path. Neither result qualifies a worker policy.
AppArmor and native mobile sandboxing remain unverified. Keep the existing
production tool and parser restrictions while evaluating a repeatable
capability probe and bounded worker launch.

## Sensitive memory protection

The sensitive-note release gates, storage and restore evidence, and
encryption option review are in the dedicated audit.
[Sensitive memory audit](sensitive-memory-audit.md)

### Ollama runtime boundary

In zero-cost mode, the release gate rejects recognized Ollama cloud model
tags and requires a pinned loopback destination for every allowed billing
category. A transport test verifies rejection before quota reservation
and provider invocation. An operator must run a trusted local daemon with
cloud features disabled. HIVE cannot verify how another process implements
an installed model alias or control that process's outbound connections.

LiteLLM's internal Ollama lookups share a process environment setting. HIVE
serializes those lookups across synchronous and asynchronous dispatches.
An asynchronous waiter yields control and can be cancelled before it
obtains the shared endpoint pin. The gateway revalidates the dispatch
after acquiring that pin and restores the original environment when done.
