# Validate real local inference on Fedora

Use synthetic prompts and documents in a fresh test workspace. RC1 was
installed on Fedora 44 x86-64 with CPython 3.12 in a network-disabled
container. That test used scripted responses. Real-model measurements
require a separately installed Ollama runtime and an authorized local
model. A small quantized model can reduce memory pressure, and instruction
following and tool use still need validation for that particular model.

## Install RC1 and verify the default

Use the verified RC1 Linux x86-64 CPython 3.12 bundle supplied for
qualification. Extract it locally, move into its directory, and create a
user-owned environment.

```sh
sha256sum -c SHA256SUMS
python3.12 -m venv .venv
.venv/bin/python -m pip install --require-hashes --no-index --find-links wheelhouse -r requirements-api.txt
.venv/bin/python -m pip install --no-index --no-deps geosgan_hive-1.0.0rc1-py3-none-any.whl
.venv/bin/python -m pip check
.venv/bin/geosgan-hive --offline-demo
.venv/bin/geosgan-hive --capabilities --json
```

Check that the capability report lists Ollama and that zero-cost mode is
configured. Verify an installed model before the session. RC1's default
exact model ID is `ollama/llama3.2`.

## Start a controlled CPU session

Keep Ollama, HIVE, and the test browser on the same host. Disconnect
external networking for the validation session while keeping loopback
available. Confirm the network state and listener scope with `ip -br link`
and `ss -lnt`. For a managed test environment, enforce an egress-deny
boundary around all test components. A local listener check alone does
not measure outbound access.

Start Ollama using the already installed model files. Use a single
parallel request and one loaded model to reduce pressure on a small
machine. Verify the installed Ollama version supports the cloud-disable
setting before allowing actual inference.

```sh
OLLAMA_NO_CLOUD=1 OLLAMA_HOST=127.0.0.1:11434 \
  OLLAMA_NUM_PARALLEL=1 OLLAMA_MAX_LOADED_MODELS=1 ollama serve
```

In another terminal, run `ollama list` and confirm the exact installed
model. Use `ollama ps` during the test to record which processor actually
serves it. If multiple devices are available, configure the local Ollama
installation for CPU-only inference and verify the reported processor.

Set distinct local operator and client tokens as described in the workspace
setup. Keep them out of shared terminal output and evidence. From the
bundle directory, start the workspace.

```sh
.venv/bin/geosgan-hive --serve --gui --enable-memory --profile lightweight
```

For another local model, use a private copy of the bundled team YAML. Set
the selected exact `ollama/<name:tag>` in the relevant team roles and the
operator-verified local profile. Keep the 0 USD cap and loopback endpoint.
Start with `--agents-config /absolute/path/to/team.yaml`. For the pause
trial, explicitly select `checkpoint.persist_mode: resumable` and point
`--checkpoint` to a separate private test database. Resumable transcripts
are stored in local plaintext SQLite.

[Workspace setup and token variables](persistent-memory-engine-m8.md) ·
[Local model selection and pause controls](local-workspace.md)

## Validate complete workflows

| Test | What to record |
| --- | --- |
| Cold and warm inference | Ollama version, exact model and quantization, processor, time to load, first response latency, and whether both processes listened only on loopback. |
| Multi-agent task | Run a synthetic comparison through automatic collaboration, then repeat with a named specialist. Record the observed route and check that specialist output contributed to the final result. |
| Conversation and memory | Create a project and conversation, save a synthetic fact, run a turn, search within the project, and confirm the fact is absent in a separate project. |
| Document processing | Upload a harmless text attachment and download it to confirm ownership. Put a synthetic approved file in the documented tool workspace. Enable the document tool for the one authorized agent and verify processing and out-of-scope denial. |
| Pause and resume | Request pause during an automatic run. Wait for the active step to finish and the run to show `paused`. Restart HIVE, use the same team config, resume as operator, and verify progress and counters carry forward. |
| Cancel and recover | Cancel a separate in-flight run and confirm the run remains cancelled when the current model response returns. Use a disposable database for interruption tests, and record the recovery outcome without retrying uncertain external actions. |
| Quota and egress | Use a separate test profile and database with a small local request budget. Verify the quota stops new dispatches and observe the next eligible window. Record the egress boundary and any network attempts. |
| Sustained run | Start with one active run, then repeat cases over a recorded time interval. Report duration, completed runs, errors, database and sidecar growth, and whether memory stabilizes. |

To sample CPU and RSS on Fedora, record both process IDs and sample
`ps -p HIVE_PID,OLLAMA_PID -o pid,etimes,%cpu,rss` at fixed intervals.
RSS is reported in KiB. Report monitored peak and idle samples separately
for both processes, workspace startup, per-task elapsed time, and
`du -h` for the database and any `-wal` and `-shm` files. If the machine
swaps or runs out of memory, record the observation and reduce model
size, context, or concurrency for a separate trial. These measurements
apply to the tested machine and model.

[Authorized document tools](web-document-engine-w7.md) ·
[Installation and rollback](install-and-rollback.md)

## Produce a machine-readable probe report

On a Fedora workstation with unprivileged user namespaces enabled, enter
a disposable network namespace before starting either server. From that
same shell, bring up loopback, start Ollama and HIVE with the settings
above, and record their PIDs. An ordinary terminal outside this namespace
cannot access either listener. Run workflow clients from inside it.

```sh
unshare --user --map-current-user --net bash
ip link set lo up
ip -br link
```

If Fedora policy prevents creating or configuring the namespace, use
an owner-controlled loopback-only VM. Keep Ollama cloud mode disabled
and verify the model is already present. For a low-memory trial, a
quantized Llama 3.2 1B model is a starting point if already available and
authorized. A 3B model can be evaluated separately if memory permits.
Model size on disk does not capture RAM needed for context and inference.
A model passing the direct probe still needs to pass the workflow table.

```sh
python3 scripts/validate_local_inference.py --model llama3.2:1b \
  --ollama-pid "$OLLAMA_PID" --hive-pid "$HIVE_PID" \
  --output fedora-inference.json
```

The script refuses a namespace with interfaces beyond loopback, disables
HTTP proxy use and redirects, requires an installed tag, and verifies that
Ollama reports zero loaded VRAM. It reports direct inference latency,
token counts, and separate HIVE and Ollama server RSS snapshots and
process high-water marks. Monitor Ollama runner child processes separately
for total inference memory and CPU. The script omits model response text.
Record actual HIVE workflow outcomes separately using the table above.
