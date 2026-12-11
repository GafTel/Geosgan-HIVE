# GEOSGAN HIVE 1.0.0rc1

This candidate combines the verified memory, API, graphical workspace,
distribution, provider recovery and manual-pause work on the development
branch. The owner determines the project license and release approval.

## Install and start

1. Install a supported Python version and prepare a user-owned environment.
   Use the candidate wheel with the API extra for the local browser workspace.
2. Generate distinct operator and client tokens and set the variables in your
   shell. Start the server with `geosgan-hive --serve --gui --enable-memory`
   and open the printed loopback address.
3. Try `geosgan-hive --offline-demo` from an empty directory to exercise the
   installed CLI with scripted responses. For real inference, separately
   install Ollama and a local model. Disable Ollama cloud features, keep it
   bound to loopback, and authorize only installed local models in the team
   configuration. HIVE does not download models.
4. Create a project and conversation, save a note, then run a conversation
   turn. Use **Runs** for automatic collaboration or a named specialist.
   Attachments stay private and require explicit handling. For document
   processing, put an authorized file in the documented tool workspace and
   enable the necessary document tool for the corresponding agent.
5. For eligible standalone runs, explicitly enable resumable storage to
   use **Pause run**. Resume as an operator with the original configuration.
   Monitor HIVE reservations and resource usage in **Settings**.

[Install, upgrade and rollback](install-and-rollback.md) ·
[Workspace and local model setup](local-workspace.md) ·
[Scoped memory API and tokens](persistent-memory-engine-m8.md) ·
[Documents](web-document-engine-w7.md)

### Offline Linux bundle

The Linux x86-64 bundle targets CPython 3.12. From its directory, verify
`SHA256SUMS`, then install the locked API dependencies and candidate wheel
in a new user environment.

```bash
sha256sum -c SHA256SUMS
python3.12 -m venv .venv
.venv/bin/python -m pip install --require-hashes --no-index --find-links wheelhouse -r requirements-api.txt
.venv/bin/python -m pip install --no-index --no-deps geosgan_hive-1.0.0rc1-py3-none-any.whl
.venv/bin/python -m pip check
.venv/bin/geosgan-hive --offline-demo
```

## Feature and platform boundaries

- Core orchestration, attachments, memory, authorization, checkpointing and
  the browser workflow are tested with synthetic data or scripted providers.
  Offline demonstrations cover authorized document tools, MCP and API
  transports, routing, tool approvals, quota exhaustion and fallback.
- The release gate permits only eligible loopback Ollama inference when
  zero-cost mode is active. Hosted provider profiles and quota logic can be
  evaluated with fixtures. An advertised free tier is insufficient evidence
  of billing protection. Remote MCP dispatch remains disabled in production.
- The browser is the desktop and mobile-facing interface. The server serves
  it on loopback. Native mobile apps and public deployment are outside this
  candidate. Provider and agent policies are managed through local team YAML.
- The pause control applies to initial automatic runs that use their configured
  model and have resumable storage enabled. The in-flight step finishes before
  pausing. Conversation turns retain their separate recovery semantics.
- Linux, Windows and macOS matrices distinguish full runtime tests from
  clean distribution installs. Fedora qualification is an offline wheel/CLI
  and API-dependency smoke in a Fedora 44 x86-64 container.
- Local software operation requires host resources. Model weights and
  inference capacity, storage, electricity and network used during optional
  setup can incur costs outside HIVE. HIVE performs no purchases or model
  downloads. Keep cloud features disabled on the trusted Ollama daemon.

## Application measurements

A Linux x86-64 fixture with Python 3.12.14 submitted four concurrent runs
per profile. Each scripted model call took 200 ms. Startup measures API
fixture readiness after imports. RSS measures the application process.
These trials exclude browser and real model memory.

| Profile | Readiness | Idle RSS | Peak RSS | Idle CPU over 2 s | Four-run batch | Peak model calls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Lightweight | 68.0 ms | 61.8 MiB | 62.2 MiB | 0.016 s | 841.5 ms | 1 |
| Balanced | 65.0 ms | 61.9 MiB | 62.3 MiB | 0.010 s | 436.7 ms | 2 |
| Performance | 160.3 ms | 61.7 MiB | 62.3 MiB | 0.002 s | 278.6 ms | 4 |

Cancellation became visible in 2.7–3.7 ms. The already-running scripted
worker exited after 197–202 ms and recorded a lease-fencing diagnostic.
The API retained the cancelled state. SQLite and its sidecar files used
630,176–638,416 bytes after the batches and cancellation probes. The
Fedora API environment occupied 404 MiB. Probes found no Ollama executable
on PATH and no listener at its default loopback port, so local model
loading, real inference and multi-hour hardware stability remain untested.

A separate lightweight trial completed 45 scripted runs in 88.22 seconds.
Median end-to-end latency was 216.61 ms and sampled RSS peaked at 62.6 MiB.
SQLite and its sidecars grew by 2,051,760 bytes. The process used 0.492
CPU seconds during this workload.

## Release security review

| Boundary | Verified control and evidence | Remaining risk and release impact |
| --- | --- | --- |
| Identity and least privilege | Token, origin and host validation, scoped project and run access, explicit tool/operation grants, owner and operator checks. API regressions and Chromium session-lock coverage. | High-impact trusted-host compromise is outside the deployment boundary. Keep the API on loopback. |
| Model output and tools | Structured tool inputs, independent authorization, bounded content framing, tool allowlists and approval binding. Offline web, parser and tool tests. | Medium. Framing alone cannot prevent misleading model output. Untrusted actions still require independent authorization. |
| Filesystem, network and credentials | Scoped paths, controlled staging, Linux checks, allowlisted outbound requests, local endpoint pinning, credential and log redaction tests. | High if a deployment enables features without the platform protections. Ordinary subprocesses provide limited containment. Production MCP dispatch remains disabled. |
| Quota and resource safety | Transactional reservations, single-use dispatch authorization, lease fencing, configured caps, bounded workers and trusted fallback policies. Retry and recovery tests. | High if the operator delegates to a daemon that can forward inference externally. The local daemon and its configuration are trusted. |
| Storage and recovery | SQLite migrations, scope checks, revision fencing, consent and expiry controls, pause and rollback drills. | Medium. SQLite and ordinary backups can hold plaintext. Expiry or deletion cannot remove old copies already outside the database. |
| Backup confidentiality | Optional Linux `age` workflow has a verified encrypt/decrypt and offline restore drill. | Medium. Key custody belongs to the operator. File-level backup encryption does not encrypt the live database. |
| Dependencies and CI | Locked resolution, official action SHAs, read-only workflow token, reproducible wheel and source packages. Prior OSV review covered 89 locked PyPI name/version pairs. | Advisory coverage and installed license metadata are evidence from the audited revisions. The 15 Pydantic warnings concern dependency TypedDict qualifiers. |

Block approval for any unresolved critical security, cost or data-integrity
defect. The evidence covers the configured controls and tested fixtures.
[Threat model](threat-model.md) · [Sensitive memory audit](sensitive-memory-audit.md) ·
[Encrypted backup workflow](encrypted-backup.md)

## License options for the owner

The owner authorized Apache License 2.0 for the eligible core. The
[provenance audit](release-licensing.md) records the clearance and its scope. Keep third-party licenses and notices, and verify exact redistribution
terms for every bundled artifact and separately selected model.

| Option | Commercial use, redistribution and contributions | Future monetization and dependency considerations |
| --- | --- | --- |
| MIT | Broad reuse, modification and commercial redistribution with copyright and license notices. Contributors can adopt the same terms. | Supports paid services and proprietary downstream editions. No express patent grant in the text. |
| Apache 2.0 | Permissive commercial redistribution with notices, change markings and explicit patent terms. | Supports commercial editions and integrations. Track NOTICE where applicable. Apache 2.0 inputs can combine with GPLv3 subject to combined-work obligations. |
| GPLv3 | Commercial sale allowed. Conveying covered combined works generally carries corresponding-source and GPLv3 obligations. | Can charge for distribution, support or a separately authorized commercial license. Proprietary redistribution of a covered work is limited. |
| AGPLv3 | GPL-style distribution requirements, plus a source offer for remote users interacting with a modified covered program over a network. | Supports commercial services and licensing. Evaluate hosted deployments and integrations carefully. |
| Proprietary | Use, copying, contribution and redistribution depend on the granted terms. | Can reserve commercial rights. A proprietary core would conflict with the approved open-source core goal. Third-party obligations still apply. |
| Open core or dual licensing | Open core licenses a defined base and separately licenses additions. Dual licensing offers alternative terms for the same covered code. | Either can support paid services. Dual licensing generally requires authority to relicense every covered contribution. Define boundaries and contribution terms before relying on this model. |

Installed Python metadata reports MIT for several direct dependencies.
The audited environment also includes Apache 2.0, BSD and MPL 2.0 metadata.
Bundling MPL-covered files can carry file-level obligations. Dependency
metadata is a screening input for the selected distribution model.
[MIT](https://opensource.org/license/mit) ·
[Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0) ·
[GPLv3](https://www.gnu.org/licenses/gpl-3.0.html) ·
[AGPLv3](https://www.gnu.org/licenses/agpl-3.0.html) ·
[MPL 2.0](https://www.mozilla.org/MPL/2.0/)

## Draft dependencies

The open drafts form one dependency chain. PR #10 targets main, and each
subsequent PR through #24 targets the preceding development branch. RC1 starts
from PR #24. Every current head except #11 is an ancestor. Both commits
unique to #11 are already present as patch-equivalent commits. They add
mobile diagnostic detail and wrap narrow navigation labels. The candidate's
Chromium test still exercises those checks. The read-only integration check
against main at `069c11a` produced the exact tree of `9a51201`. The open
drafts provide incremental review points.

## Release checklist

| Priority | Task | State | Dependency and acceptance evidence |
| --- | --- | --- | --- |
| P0 | Stack consolidation and protections | Verified | The candidate inherits the pause branch and includes both patch-equivalent PR #11 fixes. A read-only integration check against main found no conflicts. Actual integration and publication require owner authorization. |
| P0 | Exact-candidate CI | Implemented but awaiting validation | Run all eight jobs on the candidate draft and record job results. |
| P0 | Zero-cost and security review | Verified | The release boundary review, installed offline regressions and clean-install capabilities passed. The same 89 locked PyPI pairs matched the audited OSV query. Real external providers remain outside this qualification. |
| P0 | Core project license | Verified | Apache 2.0 applied to eligible core. Bundled dependency redistribution is a separate gate. |
| P0 | Standard candidate qualification | Implemented but awaiting validation | Run exact licensed-artifact CI on Linux, Windows, and macOS. Obtain owner acceptance before release. |
| P0 | Complete offline bundle redistribution | Blocked | Exact native component notices and any corresponding-source obligations remain open. |
| P0 | Release publication | Blocked | Depends on license, required CI, final acceptance and explicit owner authorization. |
| P1 | Clean install, Chromium and offline workflows | Verified | The installed candidate passed 1,459 offline tests, 17 demonstrations, desktop and mobile Chromium, clean Linux installs and the Fedora wheelhouse smoke. Exact runtime commit `52ad62c`. |
| P1 | SQLite migration and rollback | Verified | Tested synthetic databases from schemas 13 and 16 and restored their own pre-upgrade snapshots. A second process recovered a paused checkpoint after the first exited abruptly. |
| P1 | Hardware and long-running validation | Pending | Document measured application-only profile results. Real inference and long-duration device qualification need the corresponding test hardware and an installed model. |

## Follow-up validation

[Licensing provenance and redistribution review](release-licensing.md) ·
[Fedora real-model installation and test guide](fedora-local-validation.md)
