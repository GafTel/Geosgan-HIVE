# Contributing to GEOSGAN HIVE

Base work on the current development checkpoint described in
[development status](docs/development-status.md). Keep changes reviewable
and exercise the normal CLI and API entry points.

Use `uv sync --locked --no-editable --all-extras` to reproduce the project
environment. Run `ruff check .`, `python -m compileall -q src`,
`python -m pytest -q -o pythonpath= -m "not integration"` and the applicable
offline demos in that environment. Keep real credentials out of fixtures and
run provider behavior against scripted responses or local test servers.
Document intended dependency changes and regenerate the lockfile with uv.

Keep changes to authorization, persistence, cost controls and tool execution
paired with regression tests. Describe upgrade implications and verification
in the draft PR. Never assume a provider's advertised free tier enforces a
zero-spend policy.

## Maintainer settings

Protect `main` with a ruleset that requires a pull request, a reviewer other
than the author, resolved review conversations, and current passing checks
before merge. Disallow force pushes and branch deletion. Match required
checks to the check names GitHub actually reports for the Linux test
matrix, Windows test job, three distribution builds and browser smoke in
`.github/workflows/ci.yml`. Keep release candidates on stacked development
branches until final owner acceptance.

Keep the default Actions token read-only and use separate credentials only
for jobs that need them. Keep third-party Actions pinned to verified commit
SHAs. Review dependency and secret alerts using the repository features
available to the owner. Enable private vulnerability reporting if available.
Repository administration and publication remain owner operations.
