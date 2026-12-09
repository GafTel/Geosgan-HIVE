# M6 persistent memory consolidation

The trusted memory store supports local operator review and application of a
consolidation proposal. The feature starts disabled and requires an explicit
store opt-in. Project-scoped proposals also require an active project with
memory and consolidation enabled. The store rejects cross-owner and
cross-project source sets.

The operator previews an exact ordered list of two to eight source revisions
and a proposed summary. A proposal either combines observations or records an
explicit contradiction resolution with a short review note. The digest covers
the operator principal, project revision, exact proposal and verified source
contents. Applying requires an explicit matching digest and repeats the checks
in the SQLite write transaction. Changing a source, proposal or project
invalidates a previous review. A successful write increments the destination
revision, so retries cannot apply the same review twice.

The first source becomes the destination. Its previous revision and the other
source records remain available under existing retention and access policy.
Provenance records the reviewed source revisions and integrity digests.
Consolidated text has unverified trust, carries the earliest source expiration
and cannot grant permissions. The same transaction updates quota accounting,
search indexing, history and the audit log. Ordinary memory edits now enforce
byte quotas and check source visibility under the same transaction.

This is an internal trusted-runtime operation. A review frontend must display
the exact proposal and require an operator action before submitting its digest.
The digest binds that proposal and has no authentication role. This milestone
does not call an LLM or infer which conflicting statement is true. Derived
summaries may still contain information from later forgotten sources. Source
lifecycle propagation and explicit user privacy controls belong to M7.

## Storage protection

Memory content, retained revisions, SQLite WAL files and generated backups can
contain plaintext. The installed default keeps state under the user's local
state directory and uses metadata-only run persistence. Memory is separately
opt-in. Projects with stronger at-rest requirements should place the state
directory and backups on appropriately configured encrypted storage, such as a
LUKS volume on Linux, BitLocker on Windows, or FileVault-protected storage on
macOS. These are deployment options, and application-level encryption has not
been implemented or verified.

A future SQLCipher-backed database would need platform-specific packaging,
migration, authentication of backups, an OS key store or operator passphrase,
and recovery procedures. Per-field authenticated encryption would require a
different search design because a plaintext FTS index would expose indexed
content. Avoid adding either design until the key lifecycle, crash recovery and
resource cost are verified. Volume encryption protects against offline
storage access while locked. An unlocked host process, exported files and
copies on a different volume have separate protection boundaries.
Logical deletion cannot guarantee physical erasure from files, snapshots or
managed backups.
