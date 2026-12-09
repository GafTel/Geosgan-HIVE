# M7 memory privacy controls

The trusted store offers bounded export and import for explicitly selected
text records. The export path checks each record against the caller's existing
authorization in one transaction. Transfers contain content and expiration
plus an original integrity digest. They omit owner and project IDs, source
registry pointers, executable procedures, credentials and sensitive notes.
An export file is plaintext and must be treated as private user data.

An operator imports into an explicit principal and optional active project.
The destination must be authorized for project writes. Import validates the
entire batch, applies byte and record quotas in the write transaction, and
records the transfer digest and source digests as provenance. Imported content
has unverified trust. An unchanged retry for the same destination returns the
original record IDs. These IDs can refer to records the operator subsequently
deleted. This prevents a retry from recreating deliberately deleted data.
Transfer digests are integrity and replay identifiers. They do not authenticate
the author of a transfer.

Sensitive notes require a separate runtime opt-in, a human principal and a
positive per-note consent value acknowledging local plaintext persistence.
They are personal, expire within seven days, are visible only through
explicit owner access, and cannot enter recall, FTS, consolidation or export.
An expiry sweep or explicit owner inspection purges their content and revisions
after expiry. No background service runs. Stop using the note and trigger a
sweep to remove expired plaintext from live tables. Ordinary edit and
archive paths cannot retain or relabel sensitive content. Credential-shaped
inputs are refused on a best-effort basis.

Personal listings and search are owner-scoped. Project listing and search
preserve sharing within an authorized project. Direct record access and
edits remain owner-scoped for clients. Trusted agent recall may read within
its bound project and cannot substitute another project.
Ordinary direct get rejects sensitive records regardless of caller role.
Operator backup access remains a trusted-host capability.

## Disposal and encryption

A forgotten individual record loses its current content, revisions and
index entries. A deletion removes its row and cascades to its revision rows.
Consolidated text may independently retain a source's information. Derived
records, conversations, project archival, exports, SQLite WAL, snapshots and
backup copies have their own retention. They must be managed separately.
Sensitive notes are neither included in a memory transfer nor removed from a
database-level backup by deleting them later from the live database.
Application-layer encryption, secure erasure, and cascading project-wide
deletion are outside this checkpoint. See the M6 storage protection guidance.

## Archive and disposal checkpoint

The local API supports revision-checked archival and deletion. An archived
conversation can be deleted by its owner or the operator after any associated
active or resumable run has stopped. Its current message rows are removed in
the same SQLite transaction. An archived project may be deleted only after
its memory and conversations have been handled separately. Project deletion
does not silently cascade other principals' records. Expired and forgotten
individual memory rows can be deleted explicitly. Audit metadata and any
separate run checkpoints, artifacts and backups follow their own retention.

Forgetting a memory also clears the record's source pointer and free-text
provenance from its live SQLite tombstone. This applies to new forget
operations. Existing tombstones can be individually deleted. Ordinary
edits to a reviewed consolidation retain its reviewed source lineage and
can shorten its inherited expiry but cannot extend it.

Schema 16 tracks source revisions used in reviewed consolidations. Forgetting
or deleting a source removes the live content and affected revisions of
dependent summaries, including transitive dependencies and later edits. The
operation archives an affected current summary and preserves its earlier
independent revisions. Scope validation, source disposal, redaction, quota
updates and index cleanup run in one SQLite transaction. Existing v15
databases with user data receive a verified backup before migration.
Migration can recover reviewed links when both source revision and digest
remain verifiable. Older missing lineage, copies already exported, old
backups and unrelated manual copies require separate handling. Logical
cleanup does not guarantee physical erasure.
