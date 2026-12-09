# GEOSGAN HIVE development status

## Baseline and branch strategy

The December 9 remote refresh confirmed stable main at 069c11a and persistent-memory
M5 at c81c681. The audit observed 1,180 and 1,404 passing tests respectively. Work
continues on `release/v0.10-memory` from M5. Later GUI and distribution work can
stack on the memory candidate. Source snapshots and commits remain reviewable
before any owner-authorized merge or publication.

## Checkpoint 1 — installation and local defaults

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
  candidate with all extras. The checkout CLI regression group passed (7 tests).
  Follow the draft PR for commit-specific CI and candidate evidence.

## Remaining work

1. M6 consolidation. Use the existing trusted binding and memory ledger. Design
   an explicit operator approval tied to immutable source IDs, revisions and
   candidate digest. Apply edits atomically and retain source provenance.
   Contradictions need a reviewable disposition and cannot change trust or policy.
2. M7 privacy. Add scoped management, consent, retention, bounded export/import,
   deletion semantics and backup/WAL documentation. Evaluate vetted local
   encryption and OS-managed keys alongside encrypted-volume deployment. Treat
   plaintext backups and exports as separate protection boundaries.
3. M8/M9. Add scoped API routes on the existing local API and authorization
   model. Verify project/conversation isolation, credential rotation and zero-cost
   dispatch. Complete security, migration and packaging evidence for v0.10.
4. v0.11. Build the lightweight, authenticated loopback browser GUI against the
   API. Verify accessible workflows for projects, conversations, memory,
   approvals, documents, progress, cancellation and recovery.
5. v1.0. Add measured resource profiles, exercise platform distribution and
   migration/rollback, document the supported matrix and hand off candidate artifacts.

## Owner decisions and constraints

Enable required status checks and branch protection through an authorized admin.
GitHub reported that main is unprotected and Dependabot alerts are disabled. The
audit could not read code or secret scan alerts. Keep Actions token permissions
scoped and review dependency pins and build-tool advisories. Confirm project
license terms before final distribution because no tracked project license was
present at the baseline. Publication, final acceptance, and any paid service
require owner approval. Development uses no paid model calls.
