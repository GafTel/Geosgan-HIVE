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
