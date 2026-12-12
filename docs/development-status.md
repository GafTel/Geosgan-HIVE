# GEOSGAN HIVE development status

## Baseline and branch strategy

The December 9 remote refresh confirmed stable main at 069c11a and persistent-memory
M5 at c81c681. The audit observed 1,180 and 1,404 passing tests respectively. Work
continues on `release/v0.10-memory` from M5. Later GUI and distribution work can
stack on the memory candidate. Source snapshots and commits remain reviewable
before any owner-authorized merge or publication.

## Checkpoint 1 — installation and local defaults (5b56889)

- Bundled Ollama-only profile uses the existing zero-cost gate, fixed model and
  loopback endpoint. Ambient model and endpoint overrides require an explicitly
  selected team configuration. The profile does not download models.
- The CLI resolves built-in state under the platform's user-state location,
  stores metadata-only checkpoints, and offers a scripted offline demo. CI
  builds and installs both wheel and source distribution in separate fresh
  environments on Linux, Windows and macOS.
- The four existing suite jobs install the candidate conventionally and disable
  pytest's source-path injection. A malformed MCP fixture now uses a short test
  deadline because the SDK discards malformed frames and awaits a valid reply.
  Production deadlines were preserved.
- Verification commands are `ruff check .`, `python -m compileall -q src`,
  `python -m build`, `python scripts/smoke_distributions.py dist` and
  `python -m pytest -q -o pythonpath= -m "not integration"` after installing the
  candidate with all extras. Seven checkout CLI regressions, both Linux clean
  installations and all 17 installed offline demos passed. The full installed
  test run was started against the built wheel. Follow CI for platform evidence.

## Checkpoint 2 — consolidation (a8a29a5)

The stacked branch `feat/memory-consolidation` implements operator-reviewed,
opt-in consolidation, with a matching review digest required in the atomic
write. It preserves source revision provenance, keeps summaries unverified,
and applies the earliest source expiration. Ordinary edits now enforce
byte quotas and source visibility. Fifty-five focused tests passed, including
the M6 tests and existing project permission tests. See
[persistent-memory-engine-m6.md](persistent-memory-engine-m6.md).

## Checkpoint 3 — individual memory privacy (a6bfc0e)

The stacked branch `feat/memory-privacy` implements bounded scoped transfer,
operator-only atomic import with digest replay protection, and opt-in
owner-only sensitive notes with explicit plaintext consent and expiry purge.
It tightened pre-filtered project listing and retrieval isolation. A targeted
M2/M3/M5/M6/M7 regression run passed 110 tests. Complete project-wide deletion,
derived-summary privacy propagation and the public API are pending. See
[persistent-memory-engine-m7.md](persistent-memory-engine-m7.md).

## Checkpoint 4 — scoped memory and project API (1c09abb)

`feat/scoped-memory-api` adds authenticated, opt-in project, conversation and
memory routes, plus CLI startup for the loopback server. Token slot identity
persists across credential rotations. The installed default ignores an
ambient working-directory dotenv configuration unless explicitly configured.
The four targeted API tests and 13 CLI/privacy tests passed locally. The
parser-worker assertion fix from 0297d54 is included here.
See [persistent-memory-engine-m8.md](persistent-memory-engine-m8.md).

## Checkpoint 5 — local graphical workspace and resource controls (dd83d85)

`feat/local-workspace` adds a charcoal-and-gold browser workspace, a loopback
server option and lightweight/balanced/performance caps. Headless Chromium
passed at 1280 × 900 and 390 × 844 with a scripted backend, including both
automatic and selected-agent runs. The latest focused run passed 22 tests.
The first cumulative M8 run exposed a same-project sharing regression in
M7. This branch restores the existing membership-authorized project listing
and recall behavior while keeping agent recall bound to its trusted project.

## Checkpoint 6 — distribution preparation (3370ec6, ef85dfa)

`feat/portable-distribution` adds a hash-bearing uv lock, an immutable
Actions toolchain, wheel/sdist generation, optional host-specific offline
wheelhouse staging, checksum manifests and an offline browser CI job. The
installation guide covers user-level Windows and Linux paths, backup, upgrade
and rollback. Platform claims remain limited to platforms actually exercised.
The inherited package version remains 0.9.0 pending a qualified release.

## Checkpoint 7 — explicit workspace disposal (68b7838, 1c269c8)

`feat/workspace-disposal` adds archive-before-delete for conversations and
empty projects, checks project memory opt-in for API writes, and permits
explicit deletion of expired or forgotten individual memories. API actions
are revision-bound and archive/delete controls ask for confirmation in the
workspace. Ninety-one focused tests passed before the audit-pruning update.
The update replaces table-wide audit pruning with a sequence cutoff using
the same retention count.

## Checkpoint 8 — run admission and failure fencing

`feat/secure-run-admission` reserves queue capacity before registering
cancellation state, leaves one in-process worker on a replayed run ID, and
records unexpected worker failure only while the matching lease generation
is running. A stale worker cannot overwrite cancellation or a different
owner. Thirteen focused API and orchestrator regressions passed.

## Remote write blocker

GitHub denied the Git push to `release/v0.10-memory` with HTTP 403. The
connector also returned HTTP 403 for creating that development branch.
The environment identified an installation selection change as the recovery
path. Local branches and commits remain available while awaiting renewed
write access. Draft PRs and new GitHub CI runs have not been created.


1. M7 follow-through. Verify restoration on supported hosts and design
   derived-summary privacy propagation across retained revisions and backups.
2. M8/M9 follow-through. Wire durable conversation turns to normal model runs
   with trusted ownership, idempotency, cancellation and context budgets.
   Complete security, migration and packaging evidence for v0.10.
3. v0.11. Build the lightweight, authenticated loopback browser GUI against the
   API. Verify accessible workflows for projects, conversations, memory,
   approvals, documents, progress, cancellation and recovery.
4. v1.0. Add measured resource profiles, exercise platform distribution and
   migration/rollback, document the supported matrix and hand off candidate artifacts.

## Owner decisions and constraints

Enable required status checks and branch protection through an authorized admin.
GitHub reported that main is unprotected and Dependabot alerts are disabled. The
audit could not read code or secret scan alerts. Keep Actions token permissions
scoped and review dependency pins and build-tool advisories. Confirm project
license terms before final distribution because no tracked project license was
present at the baseline. Publication, final acceptance, and any paid service
require owner approval. Development uses no paid model calls.

## Local performance evidence

On the Linux Python 3.12.14 host, a synthetic run of 2,500 SQLite memory
creates at a 500-row audit cap took 5.592 seconds before sequence-cutoff
pruning and 4.737 seconds after. Both retained exactly 500 rows. This was
one paired run on a shared test host and does not establish a performance SLA.

## Recovery and first Security Engine checkpoint

The restored checkout was clean at 2a27831. Its exact locked installed suite
finished with 1,427 passed and 16 warnings. This checkpoint quotes every
stored history record on a single line, including embedded newline and Unicode
line separators. The expanded regression failed before the fix and all 22
M5 tests passed afterward. See [the threat model](threat-model.md).

The native Goal is active. The available platform controls expose neither
official quota reset timestamps nor a verified trigger for full regeneration,
so quota-based automatic resumption is unverified. If execution is interrupted,
resume here after confirming quota availability, inspect the installed
regression log, then wire normal conversation turns through the M5 binding
and lease boundary. GitHub development writes remain blocked by the previously
reported HTTP 403 until the connector grant changes.

Follow-up to e307909 applies a strict byte ceiling to the assembled M5 context.
Oversized required input is rejected before model dispatch. Optional history
framing is omitted if it cannot fit, and truncation is reported. The M5 suite
passed 23 tests. The next engineering task remains durable conversation turns
through the existing binding and lease checks.

## Conversation integration branch

`feat/conversation-turns` starts from ba421c4. The expiration sweep selects
due records before applying the batch cap, so future records cannot block
purging due content. The new synthetic regression failed first and the
combined M2/M7 suites passed 47 tests after the fix. The base checkout's
installed tests passed 143 targeted memory, routing and zero-cost checks.
Its full non-editable regression is running against the explicitly rebuilt
package in `/workspace/hive-mission-evidence/security-ba421c4/pytest.log`.

Next implement an authenticated conversation-turn submission that uses
M5 to verify conversation ownership and the active supervisor lease.
Persist the response under that lease before terminal completion. Verify
cross-owner rejection, role integrity, duplicate submissions and cancellation
without relaxing the existing zero-cost gate.

At f6ac0ba the sweep also rejects non-positive and non-integer batch values.
SQLite interprets a negative LIMIT as unlimited. The tested rejection leaves
the due record available to a valid bounded sweep. The corrected M2/M7
regression run again passed all 47 tests. Keep the GitHub write blocker and
quota recovery limitation above when continuing.

The Linux isolation probe and its host-specific limits are in
[the threat model](threat-model.md). The latest runtime changes on this
branch are f6ac0ba. Subsequent commits update documentation. The full
installed regression for the same runtime is in
`/workspace/hive-mission-evidence/conversation-recovery/pytest.log`.
If interrupted, rebuild with
`uv sync --locked --no-editable --all-extras --reinstall-package geosgan-hive`.
The package version is unchanged across checkpoints, so check that the
installed source reflects the selected revision before running
`python -m pytest -q -o pythonpath= -m "not integration"` in the locked venv.

The exact locked installed regression at ba421c4 completed with 1,428 passed
and 16 warnings in 424.01 seconds. The initially attempted regression was
stopped after detecting an older same-version install, then rerun after an
explicit package reinstall and source comparison.

The locked installed conversation-retention regression completed with 1,429
passed and 16 warnings in 433.68 seconds. The source matched the installed
runtime at f6ac0ba. Subsequent commits only changed documentation. The
installed memory integration demo passed with a scripted offline executor.

## Checkpoint 9 — durable conversation turns

On `feat/conversation-turns`, commit 9b7832f connects an authenticated
conversation owner to the existing supervisor and M5 lease boundary.
Bounded prior history is passed to the supervisor. The API does not send
it directly to specialists or enable project memory retrieval. A turn
persists its assistant response before reporting run completion. It uses
the existing zero-cost model gate and avoids automatic replay of interrupted
execution. Commit 3a6ab8a adds browser submission and run navigation.

A locked non-editable install matched the five modified runtime modules
byte for byte at 9b7832f. The API, M5 and checkpoint subset passed 47 tests.
Its regression log is at
`/workspace/hive-mission-evidence/durable-turn-api/pytest.log`.
The original stale-worker regression now covers takeovers before dispatch
and during execution, validating rejection at both boundaries. Lint and
JavaScript syntax checks passed.

For recovery, first collect the installed regression and Chromium results
from `/workspace/hive-mission-evidence/durable-turn-api/`. Reinstall the
package before final branch qualification because the browser changes
follow the API regression snapshot. Then review derived-summary privacy
on source forget/delete, starting in `memory/store.py` at
`apply_consolidation` and `transition`. Preserve existing provenance
and test retained revisions and backups explicitly. GitHub development
writes still require the previously reported installation grant. Official
full-quota reset telemetry and automatic quota-based resumption remain
unverified.

The offline Chromium smoke exercises a browser turn end to end, returns
to the conversation, and checks both the saved prompt and assistant reply.
It passed at 1280 × 900 and 390 × 844. The scripted run measured 446 ms
on this single host run. That latency excludes model inference.

## Checkpoint 10 — retention controls and qualification

Commit 0b10e65 keeps reviewed consolidation lineage and the earliest expiry
on ordinary edits. It also clears the source pointer and free-text metadata
on new forget operations. Both regressions failed before the fix. The
combined M2/M6/M7 suite passed 53 tests afterward. Commit ac397bb adds a
passing API regression that cancels a turn with its model call still running
and confirms the late result is never published.

The locked qualification environment at ac397bb matched all 86 package
source and asset files after explicitly rebuilding the package. Its results
and exact source commit are under
`/workspace/hive-mission-evidence/durable-turn-api/qualification/`. The
preceding browser checkpoint bb81a7b passed clean Linux installs from a
wheel and an sdist with verified SHA-256 checksums. Both installs ran the
offline CLI demo from a fresh directory and reported only Ollama with the
zero-cost gate configured. Those artifacts retain the inherited 0.9.0
version and are development snapshots.

The qualification inventory records the installed metadata of 86 locked
third-party packages in `qualification/licenses.tsv`. This includes MPL 2.0
terms reported by certifi and tqdm, which need to be accounted for if
redistributing the wheelhouse. Package metadata is inventory evidence.
Verify actual license files and redistribution notices before distribution.
The repository still lacks a project license. Selecting a license requires
the rights holder's decision.

Next collect both regression logs and the latest artifact checksums.
Then implement scope-bound tracking of consolidation dependencies to
enforce source forget/delete across live derived content and retained
revisions. Test transitive summaries, subsequent user edits, same-project
authorization and transactional rollback. Document separately managed backups
and legacy data that cannot be traced reliably. No GitHub writes, remote CI,
or published releases were recorded.

## Checkpoint 11 — verified qualification and transactional turn fencing

The full locked, non-editable Linux regression passed on ac397bb with 1,433
tests and 16 warnings. The previous API-runtime snapshot passed 1,431 tests
with 16 warnings. The ac397bb wheel and normalized sdist rebuilt byte for
byte in a separate checkout. Both passed clean offline Linux installations,
empty-directory CLI smoke and zero-cost capability checks. Chromium verified
durable turns on the installed package at desktop and mobile widths. All
17 offline examples passed using the installed package and the documented
working directory where required. The v13-to-v15 drill upgraded a copy
containing a synthetic run, proved the stable checkout refused the migrated
file, and successfully restored a usable v13 copy.

Commit 951b1fc adds the default conversation test using the real zero-cost
gateway with a simulated final transport. It verified a loopback Ollama
reservation for the exact request, including framed history, and zero reserved
cost. Commit cbf1b6b closes a lease-takeover race between binding validation
and the user message transaction. The synthetic race failed before the fix
and the broad conversation/memory subset passed 83 tests after it. A new
locked installed regression for cbf1b6b is running at
`/workspace/hive-mission-evidence/durable-turn-api/lease-qualified/pytest.log`.
The resource measurements are in [the workspace guide](local-workspace.md).

Exact next action after collecting the ongoing regression is to turn
`/workspace/hive-mission-evidence/durable-turn-api/qualification/derived-privacy-probe.py`
into a failing source-forget regression. It reproduced both one- and two-hop
derived summaries remaining visible, with two affected revisions retained.
Use durable, scope-bound lineage generated only by reviewed consolidations.
On forget/delete, redact affected live content and revisions transactionally
while preserving independent revisions. Include upgrade, rollback, bound
checks, existing data limits and backup behavior before release claims.

## Checkpoint 12 — transitive source disposal

`feat/consolidation-lineage` stacks on 68b6437. Runtime commit b156760
introduces schema 16 and atomically redacts known derived content when a
source is forgotten or deleted. Earlier independent revisions are retained.
The v15 migration reconstructs links only from recognizable reviewed
revisions whose scoped source digest is verifiable. Old missing lineage,
backups and copies outside the database still need separate handling.

Two failing regressions reproduced visible first- and second-order summaries
after source disposal. The exact installed b156760 package matched all
86 source and asset files. The focused run passed 92 tests, including
cross-process revision conflicts, v15 migration and restored-backup format,
transitive propagation, revision pruning and cross-scope corruption rollback.
A synthetic 1,000-summary chain redacted in 417.9 ms and retained all 1,000
independent revisions on this Linux host. The full regression of the earlier
lease runtime cbf1b6b passed 1,435 tests with 16 warnings.

Evidence for b156760 is in `/workspace/hive-mission-evidence/lineage/`.
The full regression log is `pytest.log`. Development wheel and sdist SHA-256
sums are under `artifacts/`. These are unsigned snapshots with the inherited
0.9.0 version. The GitHub installation was rechecked and remains missing
this repository. Nothing has been pushed or published.

To resume, verify the full b156760 regression, browser and install logs.
Then continue the scoped workspace attachment workflow. Reuse API
authentication, body limits and conversation ownership. Require bounded local
storage, download authorization and explicit attachment use. Start with
cross-owner and malformed-upload regressions. Use the existing parser and
tool authorization for later extraction, with uploaded bytes treated as
untrusted data. Do not bind arbitrary client artifact references to tools or
other users' data. Continue platform verification when the required
environment is accessible.

The schema 16 wheel and normalized sdist matched byte for byte in a second
checkout. Both passed offline clean installation and empty-directory CLI
checks. Chromium passed at both viewport sizes and all 17 scripted examples
passed. The rollback drill used the actual installed ac397bb runtime to
create a reviewed summary, then migrated and redacted it with b156760.
The older runtime refused the migrated database and recovered the original
summary from the pre-migration backup. Evidence is in `lineage/rollback.log`
and `lineage/demos/summary.log`.

The complete offline regression on the locked installed b156760 package finished
with 1440 passed, 16 warnings in 435.31s (0:07:15) Subsequent commits update documentation.

## Checkpoint 13 — private attachments and GitHub review

The attachment runtime is dd6fb46 on `feat/private-attachments`.
Owners can upload, list, download and remove bounded files through the
authenticated conversation API and local browser. Storage is a separate
SQLite table with foreign-key cleanup, added compatibly to schema 16.
Attachment data never enters the conversation prompt or tool context.
The installed package matched all 86 runtime source and asset files.
Forty targeted tests passed, including filename and size checks, owner
isolation, digest mismatch, quota, archive and cascaded deletion.
Chromium verified upload, download and removal using a scripted local
server. Full offline regression is in
`/workspace/hive-mission-evidence/attachments/pytest.log`.

The GitHub connector now grants repository access. The verified lineage
checkpoint bb04cb2 was pushed to its development branch and draft PR #10
was opened against main. The PR workflow run is 48421459307 and the push
run is 48421411130. Main remains at 069c11a. After the attachment regression
passes, push the attachment branch and open a stacked draft against
`feat/consolidation-lineage`. Collect both sets of CI results and fix any
failures. The next local workflow is revision-bound memory editing that
preserves retention and provenance. Official quota regeneration telemetry
is still unavailable.

## Checkpoint 14 — verified attachments and controlled suspension

The attachment commit dd6fb46 passed 1,441 installed Linux offline tests
with 16 warnings. Chromium passed upload, download and removal. Draft PR
#10 remote CI passed Windows Python 3.12, Linux Python 3.12 and 3.13,
and distribution smoke on Windows, Linux and macOS. Its push workflow
failed Python 3.11 in document-worker tests with truncated bytecode
and failed the browser job on mobile horizontal overflow. Commit 33130d3
disables bytecode writes in the capped worker and fixes narrow layout
wrapping. Qualification logs are under
`/workspace/hive-mission-evidence/attachments/ci-fixes/`.

The Goal remains active. Remaining OpenAI quota and official reset
timestamps are unavailable. The 90% development and 10% reserve are
planning targets. This window ended with a conservative work batch.
A one-time native follow-up for 2026-12-10 12:59:14 UTC was confirmed
enabled on the originating chat with inherited environment selection.
It can resume development only after verifying recovery and workspace
access. Scheduled execution and quota recovery remain unverified.

Next collect CI for the stacked attachment PR and fix failures before
qualification. Then resume the uncommitted text-edit work in
`/workspace/geosgan-hive-memory-edit`, branched from 00a3b7f. Its
two-file API/store patch is preserved as `memory-edit-wip.patch`
in the attachments evidence directory. Integrate the verified CI fixes
before finishing UI and tests. If the scheduled run cannot verify quota
recovery, resume this Goal manually after the usage display shows access.

## Checkpoint 15 — workspace memory editing and exact browser assets

The owner manually resumed the Goal from 08e7f44. Remote CI for the
attachment draft passed seven of eight jobs, including Python 3.11 after
the worker bytecode change. Chromium on the runner still reported
mobile page overflow. Attachment commit d8bc6e6 makes CI reinstall the
project and compare the served workspace assets with the checkout.
Its log narrowed the overflow to 10 pixels beyond the mobile viewport,
with all visible element boxes fitting. Commit 7b69f32 constrains panel
overflow, checks visible bounds in the smoke and was pushed to draft
PR #11. Its workflow is 48514246569.

On `feat/workspace-memory-edit`, e4157e9 adds revision-bound text edits
for active internal memories. The API preserves ownership, project,
provenance and expiry. It rejects foreign access, stale revisions,
unknown fields and oversized UTF-8 payloads. Sixty-eight targeted tests
passed. The installed e4157e9 package matched all 86 runtime source
and asset files. Chromium verified saving the new text and the
desktop/mobile layout. The wheel and normalized sdist checksums and
clean offline installation succeeded. Evidence is under
`/workspace/hive-mission-evidence/memory-edit/`.

Next collect the exact e4157e9 full local result from `pytest.log`,
then synchronize this branch and open a stacked draft after it passes.
Verify remote CI for both drafts. Continue with the remaining workspace
controls and release qualification. No official quota balance or reset
time is exposed. The existing one-time check remains subject to official
quota and matching-workspace verification. Manual continuation did not
establish automatic quota recovery.

The complete installed e4157e9 regression passed 1,442 tests with 16
warnings. The wheel and normalized sdist rebuilt byte for byte.
Fedora 44 x86-64 with Python 3.12.16 passed the offline user-level wheel
install, API dependency check and CLI smoke from an empty directory.
This was a network-disabled container test. Chromium Headless Shell
151.0.7922.34 passed the same local smoke as system Chromium. GitHub
still reported the 400-pixel root scroll width on its 390-pixel viewport;
a16073f adds diagnostics for the remotely reproducible discrepancy.

Draft PR #12 tracks the memory editor. Browser CI passed on attachment
commit de34eca in workflow 48515476584 after the diagnostic identified
the sidebar as the overflowing element. The navigation labels now wrap
and the smoke checks the narrower 320-pixel layout. The editor branch
included the same change in ba868b6 and passed its installed Headless
Shell smoke. All 17 offline examples passed on e4157e9. The next action
is to collect both full remote matrices and continue the remaining
workspace controls against the verified browser baseline.

## Checkpoint 16 — operator memory transfer in the workspace

Runtime d0fba76 adds the browser import form for operators, reusing the
scoped memory transfer API. The client uses the effective server upload
limit. Headless Chromium exported a record as a normal client and
imported it under an operator principal. The targeted 51-test suite
verified access, size, malformed input, restored text, unverified
trust, and replay. The exact installed package matched 86 source and
asset files. All 17 scripted examples passed. The unsigned wheel and
normalized sdist rebuilt byte for byte and passed clean offline
installation. Logs and hashes are in
`/workspace/hive-mission-evidence/memory-import/`.

Browser CI passed on the current attachment and editor drafts. Finish
collecting the full remote matrices for PR #11 and PR #12 and qualify
the stacked import draft. The next workspace action is to expose the
existing bounded memory search for the selected scope and verify
project isolation and accessible results. The quota reserve remains
a planning target because no official balance is exposed.

The full installed offline regression finished with 1443 passed, 16 warnings in 308.45s (0:05:08)

## Checkpoint 17 — scoped workspace search and warning review

Manual continuation resumed the Goal at fd12b7a. The current revisions of
PRs #11, #12 and #13 had passed all eight jobs. The earlier failed browser
log showed the 390-pixel viewport had a 400-pixel sidebar scroll width.
The navigation wrap fix is already in those branches. No rerun was needed.

Runtime 0726a5f exposes the bounded server search within the selected
personal or project scope. It clears results on scope changes and memory
refresh, and discards superseded responses. Installed Chromium verified a
personal match and its absence in the project scope. Forty targeted tests,
all 17 offline demonstrations and clean installs passed. All 86 package
source and asset files matched the checkout. The wheel and normalized sdist
rebuilt byte for byte. Evidence is in
`/workspace/hive-mission-evidence/memory-search/`.

The test now asserts the intended duplicate-ZIP-member warning. Remaining
Pydantic ReadOnly diagnostics are from dependency TypedDict schemas
(Pydantic 2.14.4 and LiteLLM 1.113.0) and remain visible.
The project is public and the workflow uses standard GitHub-hosted runner
labels. Account-wide billing totals are unavailable here.

Next collect CI for the stacked search draft and continue the remaining
workspace controls against the verified security boundaries. The verified
quota balance and official reset timestamp are unavailable. The 90/10
reserve remains a planning target. This manually resumed batch does not
verify automatic quota recovery.

The full installed offline regression finished with 1443 passed, 15 warnings in 299.11s (0:04:59)

## Checkpoint 18 — opt-in sensitive notes

The workspace exposes personal time-limited notes when both memory and
sensitive notes are explicitly enabled. The existing API validates
plaintext consent, ownership, retention and deletion. Displayed content
is cleared on hide, panel close, leaving Memory, lock and expiry.
Sensitive note contents stay out of ordinary listing and search.

Runtime 1c6ee41 passed 1,444 offline tests with 15 dependency warnings
on the exact installed Linux package. All 17 scripted examples,
Chromium desktop/mobile smoke, clean offline installs, and independent
byte-identical wheel and normalized sdist rebuilds passed. Commit
85450a8 adds a browser-clock expiry assertion that passed on the same
installed runtime. See `/workspace/hive-mission-evidence/sensitive-notes/`.

PR #14 passed its browser and seven of eight remote jobs at this
checkpoint. Its Windows test was still running. Continue the stacked
sensitive-notes CI, then scope the remaining workspace run controls
without widening provider authorization. The Goal is active. The
quota reserve is still a planning target because official usage is
unavailable.

## Checkpoint 19 — sensitive memory protection audit

The audit at 70e22fb covers plaintext SQLite and WAL, key custody,
encrypted backups, retention, recovery after expiry, agent boundaries,
logs and model context, and explicit consent. It compares LUKS2,
age/restic, SQLCipher Community Edition and library-backed authenticated
encryption with platform vaults. No runtime encryption dependency was
introduced. Prioritize a verified optional backup workflow and retain
transparent plaintext disclosures for v1 qualification.

A synthetic probe confirmed that an owner-bound agent could neither
inspect nor retrieve the note for context. The live value and revisions
were removed on expiry. An older plaintext backup still contained the
value, and its restored copy was rejected by the current-clock owner API.
The audit detail column did not contain the synthetic marker. The probe,
output and 60 passing focused tests are under
`/workspace/hive-mission-evidence/sensitive-memory-audit/`.

PR #15 passed all eight remote jobs. PR #14 passed seven. Its Windows
failure occurred in the positive SSE phase, which reused a two-second
malformed-response deadline. The audit branch gives the positive phase
a separate fixture with the normal deadline. The malformed and overflow
assertions and all production deadlines are preserved. The focused
Linux run passed. The earlier failed PR was not rerun.

Next verify the audit draft's Windows and browser jobs, then continue
the remaining workspace controls and release qualification. The Goal
remains active. Official quota balance and reset timestamps remain
unavailable and the 90/10 reserve remains a planning target.

## Checkpoint 20 — optional encrypted backup runbook

The Linux runbook uses age with the existing SQLite snapshot and restore
functions. It introduces no runtime dependency, key storage, or change
to the default plaintext behavior. The documented blocks passed a
synthetic Debian 13 x86-64 drill with age 1.2.1 and Python 3.12.14.
The drill checked wrong and missing identities, tampered ciphertext,
authenticated invalid SQLite, no overwrite, staging cleanup, correct
restore, and current-clock expiry after restore. It did not qualify
filesystem encryption, secure erasure or other operating systems.
The exact runbook extract, probe and result are under
`/workspace/hive-mission-evidence/encrypted-backup/`.

PR #16 browser CI passed in workflow 48659273901. Continue collecting
its Windows and other remaining matrix results. Then continue the
remaining workspace run controls while preserving explicit provider
authorization. The Goal is active. The quota reserve remains a planning
target while official balance and reset timestamps are unavailable.

## Checkpoint 21 — suspended run status and cancellation

Existing owner-scoped run endpoints now expose retry eligibility and the
wait deadline. The workspace keeps suspended status current and lets
authorized users cancel. Status reads take no lease and do not contact
providers. Selection clears the previous run's controls and artifacts.
The existing operator CLI remains the entry point for explicit recovery.

The full installed suite tested 14599ec. The remaining runtime changes
are browser-only. The installed browser smoke passed at bed524c, and
the owner-scoped API test passed after the same server revision was
reinstalled. All 17 exact-package demos and clean installs passed at
fe939c3, whose wheel and normalized sdist rebuilt byte for byte.
Checksummed artifacts for bed524c and logs are under
`/workspace/hive-mission-evidence/suspended-runs/`.

PRs #16 and #17 passed their eight-job matrices. Next qualify the
stacked suspended-run draft and scope model selection against the
configured role and provider policy. The Goal is active. The 90/10
reserve remains a planning target because no official quota balance
or reset timestamp is exposed.

The installed offline suite finished with 1445 passed, 15 warnings in 310.93s (0:05:10)

## Checkpoint 22 — operator-approved local model selection

The `feat/workspace-local-models` branch is stacked on PR #18 at
`e13a1ae`. Runtime `a0f2bbc` adds per-role `selectable_models` to the
authenticated capabilities response and a scoped per-run override. The
existing gateway remains responsible for effective endpoint binding, quota
and dispatch. Routing configurations and teams with provider-wait modes
retain their configured model behavior. Configuration editing remains a
local operator action. The scripted fixture verifies the browser sends
the selected model and the API rejects hosted, unlisted, cross-role and
cloud-tagged choices.

The installed Python 3.12.14 regression passed 1,447 tests with 15
upstream Pydantic warnings. The final Chromium 151.0.7922.34 smoke with
Playwright 1.62.1 passed at desktop and mobile widths. All 17 offline
examples, lint and compilation passed. Wheel and normalized sdist built
twice at `607744e` with identical checksums, and both installed offline
and passed the default CLI checks from empty directories. Logs and
checksummed builds are under
`/workspace/hive-mission-evidence/model-selection/`.

PR #18 workflow 48739679384 failed before the operator Memory view
appeared. The tested merge tree matched `aca4d9a`. The point of failure
was reproduced locally on the selector stack as an operator unlock with
no capabilities response. The underlying trigger was intermittent and
remains unconfirmed. Workflow 48740480451 passed its browser job with an
explicit capabilities check on `e13a1ae`. The selector branch additionally
types and verifies the fixture input before submitting and keeps the
operator import and lock assertions. CI at `607744e` pins the official
Node.js 24 revisions of checkout, setup-python and upload-artifact.
Workflow permissions, lockfile, tests and failure conditions are unchanged.

Next verify all jobs for the stacked selector draft and any remaining
PR #18 jobs. If browser CI fails, inspect the operator-unlock assertion
and the exact installed dependency versions before rerunning. If it
passes, continue with operator provider and quota visibility in Settings
using approved redacted fields and the existing zero-cost gate. Keep
provider edits constrained to explicit local operator configuration.
The Goal remains active. Official remaining OpenAI quota and reset time
are unavailable. The 90/10 reserve remains a planning target. No automatic
quota recovery has been verified; resume from this branch in the
originating Goal when execution is available.

## Checkpoint 23 — provider visibility and release-gate hardening

Branch `feat/workspace-provider-status` is stacked on PR #19. At
`f298cce`, Settings gives authenticated operators a read-only provider
view and current SQLite reservation windows. The API separates profile
eligibility from actual dispatch authorization and excludes account
identifiers, evidence details and endpoints. Quota totals retain full
integer precision. No provider connection is made by this endpoint.

At `92ee469`, a loopback requirement applies to every release-eligible
Ollama transport, independent of billing category, and recognized cloud
model tags are blocked. The offline regressions failed on the previous
package and passed with the correction. HTTPS literal loopback now pins
LiteLLM's Ollama model-info path too. The trust boundary remains an
operator-controlled, offline daemon with its cloud features disabled.

A controlled Chromium test paused an old project response after receiving
its headers. On the prior package, finishing it after lock repopulated
the locked form. The correction fences parsed responses by session
generation. Three installed Chromium passes checked the race, unlock,
memory import and provider status. The original CI failure exposed an
intermittent unlock failure. The delayed-response test independently
reproduces a session defect consistent with the symptom.

The installed Python runtime suite passed 1,451 tests with 15 upstream
Pydantic warnings. Six final focused checks, including the two HTTPS
pinning cases added after the full run started, passed. All 17 offline
examples, lint and compilation passed. Wheel and normalized sdist from
`f298cce` rebuilt byte for byte and installed from empty directories.
Evidence, including prior-package failures, is under
`/workspace/hive-mission-evidence/provider-status/`.

CI for PR #19 verified the Node.js 24 pins and passed the browser job.
Continue collecting its matrix and the PR #18 and provider-status
matrices before release qualification. Then prioritize the asynchronous
Ollama pinning lock: a bounded offline probe stalled when a second task
tried to take the process-wide threading lock on the same event loop.
The exact reproduction is `async-pin-probe.py` in the evidence directory.
Add a concurrent asynchronous regression and retain shared sync/async
endpoint isolation and cancellation safety. The Goal is still active.
The remaining quota and reset time are unobservable. The 90/10 reserve
remains a planning target and no automatic quota recovery is verified.

## Checkpoint 24 — cancellable async transport and release licensing

Branch `feat/async-ollama-pinning` is stacked on PR #20 at `703d3db`.
Runtime `eb94a90` keeps the event loop responsive while awaiting the
shared Ollama environment pin. The gateway revalidates the dispatch
after acquiring the pin. A cancelled waiter leaves the active request's
endpoint untouched. Credential resolution uses the configured endpoint
even while a different dispatch temporarily pins the process environment.

A bounded offline probe previously timed out after entering the first
coroutine. The corrected probe completed both simulated calls in
10.33 ms on this host. This measures a synthetic lock handoff. The
prior installed package also failed the new regression by inheriting
the endpoint of an in-flight call. The fixed regression covers verified
endpoint separation, cancellation, serialization and environment restore.

The installed Python 3.12.14 regression passed 1,454 tests with 15
upstream Pydantic warnings. Chromium desktop and mobile smoke, all 17
offline examples, lint and compilation passed. The checkout matched
all 86 installed runtime and asset files. Wheel and normalized sdist
rebuilt byte for byte and installed from empty directories. Evidence
is under `/workspace/hive-mission-evidence/async-pinning/`.

OSV returned no advisories for the 89 public PyPI name/version pairs in
`uv.lock`. The installed dependency license metadata is recorded in
`license-metadata.tsv` in the same evidence directory. Repository history
and package metadata lack a license for GEOSGAN HIVE itself. The owner
must identify or select the project's license before open-source release.
Continue independent development and qualification while that decision
is pending. Version metadata remains at the development baseline.

PR #18 passed all eight jobs. PR #19 and #20 passed browser and distribution
jobs. Recheck their remaining matrix jobs and the exact async draft CI.
Next inspect explicit pause and recovery against the current checkpoint
persistence mode. Follow that with exact-source platform, upgrade and
rollback qualification. Official remaining OpenAI quota and reset time
are unavailable. The 90/10 reserve remains a planning target and no
automatic quota recovery has been verified. Resume on this branch in
the originating active Goal.

## Checkpoint 25 — atomic provider-wait recovery

`feat/fenced-run-recovery` is stacked on PR #21 at `27c3dd1`. Runtime
`0be1a3d` validates the observed checkpoint generation, live lease, wait
deadline and retry eligibility in one SQLite write transaction. The old
runtime let manual resume try before the stored retry time and erased
saved checkpoint fields on expiry. The corrected path preserves the
stored transcript, counters and steps where authorized by the configured
privacy mode. This covers both synchronous and asynchronous resume.

The prior runtime failed both new recovery assertions. The current branch
passed 68 focused checks, 11 CLI recovery checks and all 1,454 installed
offline tests with 15 upstream Pydantic warnings. Chromium, lint,
compilation and all 17 scripted demonstrations passed. The CLI and
demo fixtures advance a simulated clock across retry eligibility.
The wheel and normalized sdist rebuilt byte for byte at `152502c` and
passed clean offline installs. A nonprivileged Fedora 44 container
with network disabled passed the exact-runtime wheel and API dependency
smoke at `6474581`. The two commits contain identical runtime sources.

Migration and rollback drills covered schema 13 from `069c11a` and schema
15 from `ac397bb` against the installed schema 16 runtime. Both old
runtimes rejected the newer database and successfully reopened their own
restored snapshots. The drills used synthetic data. Logs, source
comparison and build hashes are under
`/workspace/hive-mission-evidence/run-recovery/`.

PR #20 and PR #21 passed all eight remote jobs. Next verify the new
recovery draft, then wire operator recovery into the workspace's bounded
worker queue using the guarded resume transition. Keep operator
authorization and distinguish queue submission from lease takeover.
Interactive pause should use an explicit resumable checkpoint at a safe
step boundary. Keep metadata-only and durable conversation-turn
semantics intact. The project license remains an owner decision.
The Goal remains active. Official remaining OpenAI quota and reset time
are unavailable. The 90/10 target remains a planning reserve, and quota
recovery has not been verified.

## Checkpoint 26 — operator recovery in the local workspace

`feat/workspace-run-recovery` is stacked on PR #22 at `e29d88d`.
Runtime `b14edb1` adds an operator-only resume request bound to the
observed checkpoint generation. It uses the existing bounded queue and
atomically claims the checkpoint at execution time. Duplicate local
submissions leave one job pending. Cancellation by the original owner
wins before a queued recovery can start. The API never replaces run
ownership and leaves the existing lease-takeover endpoint available for
its existing purpose.

Offline regression passed all 1,456 tests with 15 upstream Pydantic
warnings. Chromium verified operator resume from the workspace. Lint,
compilation and all 17 scripted demonstrations passed. All 86 package
source files and assets match the installed runtime. The wheel and
normalized sdist rebuilt byte for byte and passed clean offline
installs. The exact wheel and API dependencies passed the Fedora 44
user-level test in a container without network access. The runtime
passed the synthetic schema 15 upgrade and rollback drill. Evidence
and checksummed builds are under
`/workspace/hive-mission-evidence/web-recovery/`.

PR #22 passed all eight jobs in workflow 48746809830. Verify the
workspace-recovery draft CI next. Implement a distinct manual pause at a
safe supervisor boundary for opted-in durable runs. Fence the pause by
lease generation, keep paused runs out of automated provider recovery,
and account for current model selection and conversation-turn isolation
before exposing the control. Retain the current authorization checks.
The project's open-source license remains an owner decision. The Goal
is active. Official remaining OpenAI quota and reset time are unavailable.
The 90/10 target remains a planning reserve. Automatic resumption after
quota exhaustion has not been verified.

## Checkpoint 27 — durable manual pause

`feat/workspace-manual-pause` is stacked on PR #23 at `20d659a`.
The runtime at `1c427b2` accepts a pause from the run owner or operator
for initial automatic runs using the configured model, with the
zero-cost gate active and resumable storage enabled. The supervisor
checkpoints between steps and releases the fenced lease. The request
is in-process until that boundary. An operator can explicitly resume
the paused run with the original team configuration. Provider recovery
does not pick up manually paused runs. The durable run counters
continue to enforce the call budget after resume.

SQLite schema 17 records the paused state. The installed prior
schema 16 runtime rejected the migrated synthetic database and
successfully opened its restored pre-migration snapshot. Evidence
includes the original cancellation state and separate restored path.

All 1,459 installed offline tests passed with 15 upstream Pydantic
warnings. Chromium exercised owner pause and operator resume at
desktop and mobile widths. All 17 scripted demonstrations, lint and
compilation passed. All 86 package sources and assets matched the
installed runtime. Wheel and normalized sdist rebuilt byte for byte
at `1c427b2`, passed clean offline installs, and the wheel passed the
Fedora 44 user-level smoke in a network-disabled container. Test logs,
rollback evidence and artifacts are under
`/workspace/hive-mission-evidence/manual-pause/`.

PR #23 passed all eight remote jobs in workflow 48808825080. Next
collect the manual-pause draft result, independently review release
readiness and qualify a versioned candidate with documented platform
coverage, upgrade and rollback. The license of GEOSGAN HIVE remains
an owner decision before open-source release. The Goal is still
active. Official quota balance and reset time are unavailable. The
90/10 target remains a planning reserve. Automatic resumption after
quota exhaustion has not been verified.

## Checkpoint 28 — v1.0.0rc1 local release qualification

`release/v1.0.0-rc1` is stacked on PR #24 at `9a51201`. RC1's runtime
and dependency versions were finalized at `52ad62c`. Both PRs #23
and #24 passed all eight jobs. The open drafts #10 through #24 form
the review chain. Every head except #11 is an ancestor, and both
divergent #11 commits have patch-equivalent browser fixes in the
candidate. The read-only integration tree against observed main
at `069c11a` matched the verified pause tree.

All 1,459 installed offline tests passed with 15 upstream Pydantic
warnings. Chromium desktop/mobile, all 17 scripted demos, lint and
compilation passed. All 86 package sources and assets matched the
installed runtime. Clean wheel and sdist installs passed. A Fedora 44
CPython 3.12.16 container installed the CPython 3.12 Linux x86-64
wheelhouse by hash without network access. The earlier failed test
attempt exhausted executor disk space. Disposable test environments
were removed before successful reruns.

The installed candidate migrated synthetic schema 13 and 16
databases to 17 and restored each predecessor's snapshot. A separate
process recovered a paused checkpoint after abrupt termination.
The 89 locked PyPI name/version pairs exactly match the previously
queried OSV set. That response contained no advisories. All provider
validation in this batch was offline or scripted. This host had
neither an Ollama executable on PATH nor a default loopback listener.

The measured lightweight fixture completed 45 scripted runs in
88.22 s. Profile, CPU, RSS, SQLite growth and cancellation results
are in the release guide and evidence directory. Evidence, wheel,
sdist and the checksummed portable wheelhouse are under
`/workspace/hive-mission-evidence/v1-rc1/`.

Next verify every RC1 draft CI job, diagnose any failure, and retain
the exact-source artifacts for owner review. The license comparison
is in the candidate guide. The owner must decide the project license
and approve publication. The Goal remains active. Official remaining
quota and reset time are unavailable. The 90/10 target remains a
planning reserve. Automatic resumption after quota exhaustion has
not been verified.

## Checkpoint 29 — conditional license and real-model acceptance

RC1 `35dff24` passed all eight exact-tree jobs on PR #25. The owner
conditionally authorized Apache-2.0 for the core and reserved brand,
model and independent commercial rights. Git and public commit metadata
establish attribution for the observed history, but no rights grant for
all incorporated contributions was found. Hold the root LICENSE and SPDX
metadata change until core rights are established. The unmodified official
Apache text is staged in the evidence directory.

The exact portable bundle contains 65 dependency wheels, including 17
with native objects. The audit extracted 78 unmodified notices. The
`tokenizers` binary wheel omits a detected license file. The hash-locked
source includes Apache 2.0 and a Cargo lock, and the published PyPI
attestation statement matches the wheel digest. Exact compiled-component
notice and source obligations remain to be verified before redistributing
the bundle. See [the licensing review](release-licensing.md).

A controlled host check found no Ollama executable, default loopback
listener or local Ollama model directory. No real-model result is
claimed. The [Fedora validation guide](fedora-local-validation.md)
covers controlled installation and CPU, memory, latency, recovery and
egress evidence using separately authorized local model files.

Next verify the contribution rights with owner evidence. As independent
work, continue binary provenance review and run the real-model guide
when an authorized host with a suitable installed model is available.
Evidence is under
`/workspace/hive-mission-evidence/v1-rc1/licensing/`. The Goal remains
active. Official quota and reset information remain unavailable and
the 90/10 target remains a planning reserve. Automatic resumption after
exhausted quota remains unverified.


## Checkpoint 30 — Owner identities and historical Vibe terms

RC1 source remains `35dff24` in draft PR #25. The licensing audit is
stacked in draft PR #26. The owner confirmed both personal identities,
project ownership, Vibe tool use, the end of their Pro subscription,
and Apache 2.0 intent. The standard commercial and consumer terms
published before the Vibe-attributed commits support eligible output
redistribution. The exact account agreement and any separate third-party
rights remain release gates. See [the audit](release-licensing.md).

A controlled offline packaging probe verified the unmodified Apache
license text and SPDX metadata in both wheel and source distribution.
No product code changed. Native provenance subjects matched 12 of 17
exact wheels. The 65-wheel portable bundle stays on hold for redistribution
pending compiled-component notice and source review. No real inference
measurements were obtained in this checkpoint.

Next map the native wheel build inputs to component licenses and
notice or source obligations, beginning with the `tokenizers` Rust
lockfile and its release build configuration. In parallel, qualify
the core-only distribution path and run the local Fedora validation
on a host with an authorized model. Evidence is under
`/workspace/hive-mission-evidence/v1-rc1/licensing/`.

The Goal remains active. Official usage and reset telemetry were
unavailable. The 90/10 target remains a planning reserve. Automatic
continuation after quota restrictions is unverified.

## Checkpoint 31 — Separate standard and offline qualification

Standard qualification files are staged privately at
`/workspace/hive-mission-evidence/v1-rc1/standard-qualification/`.
Both original and independently rebuilt RC1 artifact manifests match.
The standard directory separately verifies the wheel, sdist, source
commit, and hash-pinned requirements. Apache grant and publication gates
remain open. The complete portable archive stays held on native notices
and source obligations. The tokenizers source inventory now records the
Maturin/PyO3 configuration and 151 locked registry candidates.

The Fedora direct CPU probe compiled and produced an expected
machine-readable refusal in this Cloud environment with external
interfaces. Ollama is unavailable here and the namespace creation test
failed at the UID map. No real inference or HIVE workflow was measured.
Next run the documented qualification on a Fedora host with offline
loopback and an authorized installed model. Continue mapping native
build inputs, features, licenses, and source obligations independently.
The release runtime source is still `35dff24`. Official quota telemetry
and automatic recovery remain unverified. Keep the 90/10 planning reserve
and the existing Goal active.

## Checkpoint 32 — Apache 2.0 standard candidate

The exact runtime remains `35dff24`. Reviewed the official historical
commercial and consumer assignments and the separate Usage Policy.
All 23 Vibe-attributed diffs were checked for provenance markers and
binary changes. No concrete third-party grant conflict surfaced.
The owner-approved Apache 2.0 text and PEP 639 metadata are applied
to the eligible core. Preserve the existing history and keep the
offline bundle held separately.

Next verify reproducible builds, license inclusion, clean installs and
CI for this exact candidate. Keep artifacts private until owner
approval. The Fedora Ollama probe remains ready for an authorized host.
Native wheel obligations remain open. Preserve the active Goal and
90/10 reserve estimate. No official quota telemetry is available.

## Checkpoint 33 — CI de integración y calificación independiente

El run 48873514227 completó ocho trabajos con éxito para
`86aa579cb37f383f3a6f934be0c934599f7aa7b9`. El runtime de
`35dff24` sigue intacto. Aceptación real en Fedora pendiente del
informe del propietario. Bundle offline retenido. Reanudar comparando
la configuración de compilación publicada de tokenizers con las marcas
binarias y continuar el inventario y los avisos por cada wheel nativo.

La rama documental separada registra diagnóstico de Fedora y criterios
para calificar inferencia remota. Goal activo y reserva 90/10 estimada.

## Checkpoint 34 — Investigación de proveedores y binarios

Investigación local en `research/v1.1-zero-cost-cloud`, desde
`df78999`. Se verificaron 18 fuentes oficiales con copias y SHA-256 en
`/workspace/hive-mission-evidence/v1-rc1/cloud-research/`. Ningún
proveedor está calificado para producción. Priorizar pruebas
sintéticas del vínculo de facturación y, por separado, la revisión
documental de Gemini, Groq, Cloudflare y OpenRouter.

Los 17 wheels nativos tienen un inventario de marcadores binarios
y hashes por objeto. Resolver avisos de crates y fuentes incorporadas
antes de distribuir. El candidato `86aa579` y runtime `35dff24`
siguen congelados, con aceptación Fedora pendiente. Goal activo.
Reserva 90/10 estimada. Telemetría de cuota no verificada.

## Checkpoint 35 — v1.1 M1, vinculación y caducidad de evidencia

Rama `dev/v1.1-zero-cost-cloud`, desde `61bc26c`. Dos regresiones
fallaron antes del cambio. La evidencia de un endpoint concreto
aceptaba una solicitud cuyo endpoint faltaba. La comparación textual
de fechas podía mantener vigente evidencia caducada si el huso
horario de la fila difería del reloj. La corrección usa la identidad
del endpoint y compara instantes, también para filas ya almacenadas.
Se conserva la puerta de producción y no se habilita proveedor alguno.

La revisión de proveedores sigue documental. Gemini, Groq, Cloudflare
y OpenRouter requieren evidencia independiente de una barrera de cobro
vinculada a una cuenta, credencial y operación concretas. Próxima tarea
de implementación: pruebas sintéticas para enlazar alcance de cuota,
operación y referencia de evidencia en el registro existente. Las
reglas de fallback, reconciliación y exposición de estados se validan
después sin activar despacho remoto.

En paralelo se verificó el componente llhttp y su aviso MIT en el
wheel exacto de aiohttp. Bundle offline retenido. El candidato
`86aa579`, el runtime `35dff24`, Apache 2.0 y el kit privado de
Fedora siguen intactos. La aceptación real espera el informe del dueño.
Goal activo y reserva 90/10 estimada.
