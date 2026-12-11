# Local graphical workspace

Install the API extra and configure distinct random local tokens as described
in [the scoped memory API guide](persistent-memory-engine-m8.md). Launch with
`geosgan-hive --serve --gui --enable-memory`. Open the printed/configured
loopback address `http://127.0.0.1:8377/` and unlock with your local token.
The browser workspace keeps tokens in page memory. Locking or reloading
clears them. The server requires API authentication for user data and validates
Host and Origin. Static assets are bundled and use no CDN.

The workspace supports automatic or named-agent tasks, run status, cancellation,
recorded events, registered artifact downloads, approvals, projects, durable
conversation turns, conversation notes, private attachments, memory
management, local model selection for tasks, and usage status. **Run turn** starts a
supervisor run and links it to the selected conversation. **Add note**
saves the message. Provider configuration is managed through the local team YAML.

| Profile | Concurrent runs | Outstanding run cap | Parallel agents | Output tokens per call cap | Task character cap |
| --- | ---: | ---: | ---: | ---: | ---: |
| Lightweight | 1 | 4 | 1 | 384 | 8,000 |
| Balanced | 2 | 8 | 2 | 768 | 14,000 |
| Performance | 4 | 16 | 4 | 1,536 | 20,000 |

Bundled local startup defaults to lightweight. `--profile balanced` and
`--profile performance` select the other profiles. Tighter team output limits
still apply. Custom YAML also retains tighter team concurrency. Profile
selection affects application-side caps and does not change model weights,
hardware acceleration, package dependencies or zero-cost authorization.
GEOSGAN HIVE does not fetch models.

The operator resource view reports on-demand application process CPU time and
database size, plus resident memory where Linux `/proc` is available. Tests
on this Linux host measured 0.026 seconds for fixture loopback server startup,
64,716,800 resident bytes, 378,856 database and sidecar bytes, and 0.004 CPU
seconds over two idle seconds. An automatic scripted browser run completed
in 369 ms. These are measurements from a scripted fixture. They exclude
Ollama loading and real inference and establish no minimum hardware claims.

For a reproducible browser walkthrough, install the dev/API extras and have
Playwright and Chromium available. Set `HIVE_CHROMIUM` to an existing
Chromium executable and run `python scripts/smoke_gui.py`. The smoke starts
an ephemeral loopback server and blocks off-origin requests in Chromium.

The archive/delete controls require an explicit confirmation. Empty archived
projects and archived conversations can be deleted through their scoped API
actions. Archive remains a separate state change. See [the disposal notes](persistent-memory-engine-m7.md)
for the retained copies and the revision rules.

## Scripted profile measurements

These are single observations per profile on the shared Linux x86-64 host
running Python 3.12.14. A fresh process used four concurrent in-process API
submissions and a scripted 200 ms model response for each run. Each fixture
used the same profile caps as CLI startup. Python imports and browser memory
were outside the measured startup interval.

| Profile | API fixture readiness | Idle RSS | Peak process RSS | Four-run batch | Peak concurrent model calls |
| --- | ---: | ---: | ---: | ---: | ---: |
| Lightweight | 114 ms | 59.7 MiB | 60.1 MiB | 835 ms | 1 |
| Balanced | 101 ms | 59.7 MiB | 60.3 MiB | 439 ms | 2 |
| Performance | 118 ms | 59.7 MiB | 60.3 MiB | 235 ms | 4 |

Cancellation became visible in 6–8 ms. The already-running simulated model
worker exited around 197–203 ms after cancellation. Idle sampling recorded
0–0.001 CPU seconds over two seconds. The database and its sidecar files used
609,576 bytes after the batch and cancellation. The clean core installation
with dependencies occupied about 305 MiB under `du -sh` on this host. A
headless Chromium desktop run with a different scripted model took 409 ms.
Local model loading, real inference, battery use and Windows/Fedora
performance still need hardware-specific measurements.

## Private conversation attachments

Conversation owners can attach, download and remove local files from the
conversation panel. The maximum is 256 KiB per nonempty file, eight files
per conversation and 256 files per database. API request and response limits
can reduce the effective file size. Archived conversations allow download
and removal of existing attachments. Removing an archived conversation
removes its attachments from live storage.

Attachments are private to the conversation owner, subject to current project
membership. They are stored as bytes in the local SQLite database. Downloads
use a generic binary media type and a verified content digest. An uploaded
file stays in the conversation panel until explicitly downloaded or removed.
Model prompts and tools have no automatic access to these bytes. Backups and
copies already downloaded follow their own retention. SQLite storage follows
the same at-rest protection limits as conversation history.

## Editing memory text

Open **Edit memory** on an active internal text record to revise its content.
The editor checks the revision shown when you opened it. If another client
saved a change first, reload the memory before trying again. Editing text
preserves the record's owner, project, type, provenance and expiry.

## Importing a memory transfer

An operator can select a memory scope, choose an exported JSON transfer
file, and select **Import into selected scope**. The server validates
the whole transfer before committing any records. It applies the configured
request limit, destination checks, expiration rules and quota. Imported
records are unverified and owned by the operator. Repeating the same
transfer to the same destination returns the original record IDs.

## Searching memories

Select **Personal** or a project in the Memory panel and submit a search term.
Results use the server's scoped retrieval rules and show up to ten matching
excerpts. Changing scope or refreshing the memory list clears the previous
results. A response from a superseded search cannot repopulate the list.

## Sensitive notes

When the server is started with both `--enable-memory` and
`--enable-sensitive-notes`, open **Sensitive notes** to create a personal
note. Choose a retention period and explicitly consent to local plaintext
storage. Keep the note ID to open it again. The owner can show, hide or
forget an active note. The workspace clears displayed content when closing
the panel, leaving Memory, locking the workspace or reaching the displayed
expiration. Sensitive notes are excluded from search, ordinary listing and
export. The server purges expired content when it encounters the note or
runs an expiry sweep. SQLite backups can still contain older copies.

## Suspended runs

Open a suspended run in **Runs** to see whether it is waiting for an
eligible provider or ready for operator recovery. The panel shows the
checkpoint's retry eligibility time and wait deadline when available. Run owners can
cancel from that panel. Browser polling reads local status without
contacting a provider or taking a lease. For an eligible durable checkpoint,
an operator can select **Resume run**. This queues the observed checkpoint
generation using the same worker limits as a new run. The existing run
owner can continue monitoring or cancel the run. Conversation turns use
their separate terminal cancellation and recovery rules.
Operator recovery respects the stored eligibility time and acquires the
checkpoint lease atomically. A recovery attempt after the wait deadline
marks the run failed and retains the transcript and counters already stored
under its privacy mode.
[Recovery worker and CLI](../README.md#recovery-worker-and-cli)

An operator API client can send `POST /v1/runs/{run_id}/resume` with
`lease_generation` from the current run detail. A `202` response acknowledges
the request, and `queued: false` indicates that the same run already has local
work pending. A `409` indicates the checkpoint changed or is ineligible.
Check the run detail to confirm the outcome.

## Selecting a local model for a task

The **Runs** form uses the configured default unless you choose an approved
alternative. Add `selectable_models` to the corresponding supervisor or
specialist block in the team YAML to offer alternatives. Each exact
`ollama/<model>` ID must already have an eligible zero-cost profile with
local-inference evidence. Use an offline Ollama daemon with cloud features
disabled and approve only models installed on that daemon. The workspace
does not probe, install, or download models.

The supervisor preference applies to automatic tasks. A named-agent task
changes that specialist's preference for that run only. Existing fallback
and dispatch policies apply. The selector is unavailable when a routing block
is configured or the team can suspend while waiting for a provider, because
operator recovery reloads the team configuration. Conversation turns keep
their existing configured policy.

## Monitoring providers and local quotas

Unlock with an operator token and open **Settings** to see registered model
profile eligibility and quota counters for each local account group. The
counters come from HIVE's durable reservations in the current quota window.
They include reserved requests or bounded tokens and can be higher than
actual model consumption. The panel does not poll the provider or verify
service availability. It omits endpoints, credentials, account identifiers
and evidence details. A quota window appears after the first reservation is
recorded. To change provider configuration, edit the team YAML as the local
operator and restart the service.


## Pausing a run

**Pause run** is available for the initial execution of an automatic task
using its configured model, with the zero-cost gate active and resumable
storage explicitly enabled. Pause takes effect at the next supervisor
boundary after the active step finishes. Pending pause requests are held in
the active process until that boundary. Paused runs are excluded from
automatic provider recovery. An operator can resume a paused run with the
original team configuration. Owners can still cancel a paused run.

The resumable mode stores the transcript in local plaintext SQLite.
Schema 17 records manual pause states. For rollback, restore the snapshot
from before the migration using the previous version and a separate path.
