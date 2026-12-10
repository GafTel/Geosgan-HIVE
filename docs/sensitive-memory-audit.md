# Sensitive memory protection audit

This audit covers opt-in personal notes at checkpoint d516ccd. The threat
model includes an attacker with access to a copied database or backup, an
unauthorized client or agent, and accidental exposure through logs, model
context, restored data or browser state. A running process and its host
account are trusted. A compromised running host can read data already
available to that process. No application encryption is enabled.

## Existing controls and residual exposure

| Area | Verified control and remaining work |
| --- | --- |
| Encryption at rest | The memory store uses ordinary SQLite in WAL mode. Sensitive content and revisions are plaintext. Owner-only POSIX permissions reduce access by other OS users when applied. The database, WAL, filesystem snapshots and host crash or swap artifacts need separate protection. Windows filesystem permissions and full-volume coverage require platform-specific verification. |
| Local keys | HIVE creates no memory encryption keys. Any deployment-level encryption depends on the platform's unlock and recovery setup. Future application keys need a supported OS vault, fail-closed access, rotation and a tested recovery process. |
| Backup and restore | The SQLite Backup API produces a consistent, integrity-checked plaintext file. A checksum or SQLite integrity check does not provide confidentiality. The automatic pre-migration backup is subject to the same exposure. Protect the backup destination itself and control access to any restored copy. |
| Retention and deletion | The sensitive-note API accepts an explicit lifetime from 60 seconds to seven days. Owner access checks the trusted clock. Expiry removes the live sensitive value and revisions when encountered or explicitly swept. The bounded sweep has no background schedule. Forget clears content, provenance and revisions from live tables. Those operations leave operational metadata and do not establish physical erasure. |
| Expired data recovery | A synthetic probe found the note in a pre-expiry plaintext backup after the live value and revisions were removed. The restored database still contained the value until the current-clock owner API rejected it and applied expiry. Raw access to a backup, database pages, WAL, exports or older snapshots remains outside the application access check. Previously forgotten notes can also return when an older eligible snapshot is restored. |
| Cross-agent access | Explicit inspection requires a human principal and exact owner match. Ordinary get and list, index candidate selection, and export exclude sensitive records. The conversation runner injects only results from scoped retrieval and does not call sensitive-note inspection. Arbitrary host filesystem or database access would bypass these application controls and must stay outside agent permissions. |
| Logs and model context | Memory audit rows contain principal, IDs, operation, status, reason and integrity digest. A synthetic marker was absent from the audit detail column. API validation errors use a fixed redacted envelope and the normal runtime uses warning-level logging. The digest and note ID are still metadata. Proxy logging, crash capture, browser diagnostics, and manual pasting into ordinary chat require separate controls. |
| Consent and browser exposure | Both memory and sensitive-notes features require opt-in. Creation requires the plaintext-consent value and a bounded lifetime. Inspection is by ID. The browser clears displayed text on hide, panel close, leaving Memory, lock and expiry. A privileged browser extension, screen capture or unlocked device can still see text while displayed. |

The probe used a synthetic note, two principals, a temporary database and a
controlled clock. It verified owner-only inspection, retrieval exclusion,
revision removal at expiry, audit-detail exclusion and the restored-backup
risk. Repeat the authorization and browser assertions on the installed
candidate. Do not collect real note text as evidence.
See the evidence location in the development checkpoint.
[Development status](development-status.md)

## Free and open-source options

| Candidate | What it could protect | Qualification and decision |
| --- | --- | --- |
| LUKS2 with cryptsetup | A Linux state volume or backup volume while locked. The database, journal and temporary snapshot all need to be on the protected volume. | Use as an operator-managed deployment option. It adds no application dependency. It does not protect an unlocked host or files copied outside the protected volume. Verify mount coverage, unlock, recovery and logout behavior before making a platform claim. [cryptsetup](https://gitlab.com/cryptsetup/cryptsetup) |
| age or restic | age provides encrypted file transport and backup storage. restic adds an encrypted repository and retention management without hosted storage. | Prefer an optional documented backup workflow before integrating either tool. Stage the SQLite snapshot only on appropriately protected storage, keep decryption material separate, and verify offline restoration. Older snapshots remain recoverable with the key. [age](https://age-encryption.org/) · [restic](https://restic.net/) |
| SQLCipher Community Edition | Full SQLite database encryption with an established SQLite-compatible implementation. | Evaluate after v1 qualification. A full migration must cover every database connection, WAL, FTS, snapshots, rollback, native dependency licensing and packaging for Windows and Linux. Require a wrong-key test and byte-level checks of the database and sidecars before claiming coverage. [SQLCipher source](https://github.com/sqlcipher/sqlcipher) |
| libsodium or Python cryptography plus an OS key store | Authenticated encryption of selected note payloads, with metadata left visible unless redesigned. | Consider only if an explicit requirement makes full-database encryption unsuitable. Use maintained AEAD primitives and documented library formats. Account for revision and backup copies, nonce management, migration, key loss and rotation. An OS vault adapter must reject insecure fallback backends. [libsodium](https://libsodium.gitbook.io/doc/) · [cryptography](https://cryptography.io/) · [keyring](https://keyring.readthedocs.io/) |

The Linux platform vault candidate is an OS Secret Service implementation
such as GNOME Keyring or KWallet where configured. Windows Credential Manager
or DPAPI and macOS Keychain are native integrations to evaluate separately.
They have different unlock and recovery semantics. HIVE must verify the
actual backend and refuse missing, locked or insecure storage. Keys must stay
out of SQLite, exported snapshots, command-line arguments and logs. A future
backup key must have a documented offline recovery path independent of the
database it protects.

## Release priorities and acceptance evidence

1. Preserve the opt-in plaintext default and disclose backup exposure, lazy
   expiry, and visual exposure in release and deployment guidance. Keep
   new encryption dependencies out of this candidate until their threat
   coverage and packaging are verified.
2. Use the optional Linux age runbook for environments with an independently
   verified protected staging volume. The synthetic drill passed wrong and
   missing key, corrupt payload, no-overwrite, clean staging, and restored
   expiry checks. Memory-backed or volume encryption, physical erasure, and
   other platforms were outside that drill. [Encrypted backup runbook](encrypted-backup.md)
3. Before adding an application encryption mode, verify the key lifecycle
   across platforms, including missing vaults, locked vaults, rotation, key
   loss, rollback and cloud-free offline recovery. Use the existing SQLite
   backup and integrity checks or an equivalent verified mechanism.
4. For any confidentiality claim, verify the exact protected surfaces with
   synthetic markers across database, sidecars, revisions, restore paths,
   audit, error responses and model context. Preserve exact owner and agent
   authorization checks. Document every remaining plaintext surface.
5. Keep secure erasure outside release claims. Measure expiry handling and
   backup retention separately. A restored snapshot must be treated as
   sensitive even when the current-clock API rejects its expired records.
