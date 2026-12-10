# Optional encrypted backups on Linux

This operator workflow uses age recipient encryption and HIVE's existing
SQLite snapshot and restore functions. It needs no network or hosted
storage once the tools are installed. Run it with the HIVE environment's
Python, GNU coreutils and age. The verified combination for this checkpoint
is Debian 13 x86-64, Python 3.12 and Debian age 1.2.1.

Use an already protected, unlocked staging filesystem for plaintext
temporary files. Verify it covers the configured staging path before
running either operation. The live HIVE database, WAL and automatic
pre-migration backups require their own protection. HIVE does not create,
unlock or verify encrypted volumes. The encryption recipient can be kept
with deployment metadata. Keep the corresponding identity separately
under access control and test recovery before relying on it. If the
identity is lost, the backup may be unrecoverable.

Use a trusted directory for the ciphertext output. The backup command
publishes the finished ciphertext without overwriting an existing file.
The decrypted restore is written to a fresh destination on protected
storage. Directory cleanup removes temporary entries and offers no
physical erasure guarantee.

## Create an encrypted backup

Set these shell variables to absolute operator-controlled paths and an age
recipient. Run the block as a fresh Bash process so the cleanup applies
only to its own temporary directories.

```bash
set -eu
umask 077

# HIVE_DATABASE, HIVE_PROTECTED_STAGING, HIVE_BACKUP_OUTPUT and HIVE_AGE_RECIPIENT
# must be set by the operator. HIVE_BACKUP_OUTPUT is a new absolute file path.
: "${HIVE_DATABASE:?}" "${HIVE_PROTECTED_STAGING:?}" "${HIVE_BACKUP_OUTPUT:?}" "${HIVE_AGE_RECIPIENT:?}"

plain_stage="$(mktemp -d -- "$HIVE_PROTECTED_STAGING/hive-backup.XXXXXXXX")"
trap 'rm -rf -- "$plain_stage"' EXIT
cipher_stage="$(mktemp -d -- "$(dirname -- "$HIVE_BACKUP_OUTPUT")/hive-encrypted.XXXXXXXX")"
trap 'rm -rf -- "$plain_stage" "$cipher_stage"' EXIT

snapshot="$(python -I - "$HIVE_DATABASE" "$plain_stage" <<'PY'
import sys
from geosgan_hive.memory.backup import backup_database

print(backup_database(sys.argv[1], sys.argv[2]).path)
PY
)"
age --encrypt --recipient "$HIVE_AGE_RECIPIENT" --output "$cipher_stage/backup.age" "$snapshot"
ln -T -- "$cipher_stage/backup.age" "$HIVE_BACKUP_OUTPUT"
```

## Restore to a new database path

The identity variable names a private key file. Keep its contents out
of shell history, logs and process arguments. Select a new destination
on protected storage. Keep the live database in place until the restored
copy is inspected and accepted.

```bash
set -eu
umask 077

# HIVE_BACKUP_INPUT, HIVE_AGE_IDENTITY, HIVE_PROTECTED_STAGING and HIVE_RESTORE_PATH
# must be set by the operator. HIVE_RESTORE_PATH is a new absolute file path.
: "${HIVE_BACKUP_INPUT:?}" "${HIVE_AGE_IDENTITY:?}" "${HIVE_PROTECTED_STAGING:?}" "${HIVE_RESTORE_PATH:?}"

plain_stage="$(mktemp -d -- "$HIVE_PROTECTED_STAGING/hive-restore.XXXXXXXX")"
trap 'rm -rf -- "$plain_stage"' EXIT

age --decrypt --identity "$HIVE_AGE_IDENTITY" --output "$plain_stage/backup.db" "$HIVE_BACKUP_INPUT"
python -I - "$plain_stage/backup.db" "$HIVE_RESTORE_PATH" <<'PY'
import sys
from geosgan_hive.memory.backup import restore_database

restore_database(sys.argv[1], sys.argv[2])
PY
```

The SQLite restore verifies integrity and refuses an existing destination.
A successful decrypt and restore establishes readability and integrity for
that recovery exercise. A recipient can decrypt the file, but anyone with
the public recipient can create ciphertext for it. Verify the source of a
backup independently before accepting it.
Review retention and reapply disposal decisions for changes after the
snapshot before making the restored copy available. Treat older backups
and their restores as sensitive through their own retention lifetimes.

Encrypting a backup does not encrypt the live database or erase earlier
copies. The ciphertext can be read by anyone who obtains a working
identity. A compromised unlocked host may still read staged or restored
plaintext.
[age project](https://age-encryption.org/) · [Sensitive memory audit](sensitive-memory-audit.md)
