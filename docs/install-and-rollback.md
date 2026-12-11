# User-level installation, upgrade and rollback

Use a supported CPython installation and a virtual environment that belongs to
your user account. On Fedora or another Linux distribution, use the Python
provided by the operating system where compatible. The core wheel is built
as a pure Python wheel. Its dependencies may have platform-specific wheels.

## Install from a local wheel

On Linux or macOS:

```sh
python3 -m venv "$HOME/.local/share/hive-venv"
"$HOME/.local/share/hive-venv/bin/python" -m pip install "/path/to/geosgan_hive-VERSION-py3-none-any.whl[api]"
"$HOME/.local/share/hive-venv/bin/geosgan-hive" --offline-demo
```

On Windows PowerShell:

```powershell
py -3.12 -m venv "$env:LOCALAPPDATA\hive-venv"
& "$env:LOCALAPPDATA\hive-venv\Scripts\python.exe" -m pip install "C:\path\to\geosgan_hive-VERSION-py3-none-any.whl[api]"
& "$env:LOCALAPPDATA\hive-venv\Scripts\geosgan-hive.exe" --offline-demo
```

Omit `[api]` for the CLI alone. A regular installation downloads dependencies
from the configured Python registry. Use the wheelhouse workflow below for
an offline installation. Neither installation starts a model service or
downloads a model. A real default run requires a local Ollama daemon and an
already installed `llama3.2` model. See [the local workspace guide](local-workspace.md)
for authenticated browser access.

## Offline wheelhouse

Build from a clean Git revision with a trusted Python and uv. Install the
build frontend using `python -m pip install build==1.6.1`. Run
`python scripts/build_distributions.py /path/to/empty/output --wheelhouse`.
The command builds the wheel and source distribution, exports the locked API
dependency requirements, downloads matching binary packages for the build
host, and writes the source commit and SHA-256 manifest. The optional
wheelhouse is specific to the target OS, architecture and compatible Python
ABI. It is not a standalone copy of Python or Ollama.

Verify the supplied checksums and install into a fresh environment using
that environment's Python:

```sh
python -m pip install --no-index --find-links wheelhouse --require-hashes -r requirements-api.txt
python -m pip install --no-index --no-deps geosgan_hive-VERSION-py3-none-any.whl
python -m geosgan_hive --offline-demo
```

The build produces unsigned artifacts. A matching checksum checks file
integrity against the manifest and does not verify publisher identity.
The project provides no signed native installer. The locked resolution is
cross-platform, while wheelhouse availability must be verified per target.
The build script sets `SOURCE_DATE_EPOCH` to the source commit timestamp.
Compare independently built wheels before making a bit-for-bit reproducibility
claim about a given platform and toolchain.

## Upgrade and rollback

1. Stop the local server and retain the current install, YAML, database and
   any separately managed backup/export files.
2. Snapshot the current database with the existing SQLite backup API. Use
   a private directory on appropriately protected storage.
3. Restore the snapshot to a new path and upgrade that copy first. Use a new
   Python environment and pass `--checkpoint PATH` to select the restored file.
   Verify the offline demo, capability report and expected user data.
4. Switch only after validation. If rollback is needed, start the prior
   environment with the validated prior-schema backup. Do not point the prior
   version at a migrated copy. Changes after the snapshot remain in the
   migrated copy and need an explicit reconciliation decision. A restored
   backup can contain data you forgot after the snapshot. Review and reapply
   those disposal decisions before using the restored copy.

The local Python backup tools are exposed by `geosgan_hive.memory.backup`:

```python
from geosgan_hive.memory.backup import backup_database, restore_database

snapshot = backup_database("/private/current.db", "/private/backups")
# Use the generated backup path and a new destination.
restore_database("/private/backups/geosgan-hive-backup-....db", "/private/rollback.db")
```

Linux verification at development revision `6474581` exercised synthetic
schema 13 and 15 databases from `069c11a` and `ac397bb`. The current runtime
migrated them to schema 16. The prior runtimes rejected the newer databases
and reopened the restored pre-migration snapshots. The drills verified a
historical cancelled run and a memory summary dependency. They used separate
database files and Python environments. The schema 13 runtime used a
verified source checkout.

Schema 17 introduces manual pause states. An installed schema 16 runtime
rejected the migrated synthetic database and reopened the pre-migration
snapshot in the rollback drill. Keep that snapshot and the previous
environment for rollback.

Avoid copying just the main file of an active WAL-mode database. Neither
forgetting a memory nor uninstalling the app removes data from backup copies.
To uninstall, stop the server and remove the dedicated virtual environment.
Keep user state and backups until you decide to dispose of them separately.
See the privacy controls and the optional verified Linux backup workflow.
[Memory privacy](persistent-memory-engine-m7.md) · [Encrypted backup runbook](encrypted-backup.md)

## Troubleshooting

| Symptom | Check |
| --- | --- |
| Local inference is unavailable | Start Ollama and verify the configured model is already installed. Use `--offline-demo` to check the application independently. |
| Browser unlock fails | Confirm the server is running on its configured loopback address and use a token from the intended client or operator slot. |
| API startup fails | Install the API extra and provide a random operator token distinct from configured client tokens. |
| Document access is disabled | Check the capability report. File and parser operations fail closed when the platform lacks the required sandbox primitives. |
| An older version refuses the database | Restore a backup made before migration to a new path. |
