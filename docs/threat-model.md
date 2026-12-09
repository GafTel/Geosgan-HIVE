# Core security threat model

The trusted boundary comprises the local OS account, orchestrator, SQLite
repository, tool gateway and loopback API. Model output, external data and
stored conversation content are untrusted. A compromised host account or
arbitrary code already running inside the trusted process is outside this
boundary.

| Priority | Threat and impact | Existing control and residual risk |
| --- | --- | --- |
| P0 | A model requests a paid provider, retries excessively or races reservations | The zero-cost gate restricts default inference to approved loopback Ollama and uses durable quota reservations. Keep provider qualification fail-closed. |
| P0 | A client crosses project or run boundaries, or a stale worker commits | Trusted actor binding, membership checks and SQLite revision or lease fencing. Exercise revocation, retries and cancellation before enabling conversational inference. |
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
