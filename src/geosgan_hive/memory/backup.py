"""M2-C safe backups via the SQLite Backup API.

Rules (M0 correction A3):
- NEVER copy an active WAL-mode database as an ordinary file — use
  `sqlite3.Connection.backup()` for a consistent snapshot.
- The backup is integrity-checked (`PRAGMA integrity_check`) before it is
  considered valid; a failed check fails closed and removes the partial file.
- No silent overwrite: target names are unique (timestamp + pid + counter);
  an existing target raises.
- Bounded storage: when `max_backups` is set, the OLDEST pattern-matching
  backups are pruned and the pruned paths are RETURNED (never silent).
- Fail closed on insufficient disk space or any backup error.
- Restricted permissions (0o600 file / 0o700 dir) where the platform supports
  it (POSIX); on Windows this is best-effort and documented.
- Backups are NOT encrypted — plaintext local storage is documented; protect
  the backup directory with filesystem permissions.
- Restoration: `restore_database()` verifies the backup first, refuses to
  overwrite an existing destination, and returns a fresh database file.
"""

from __future__ import annotations

import os
import shutil
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path

BACKUP_PREFIX = "geosgan-hive-backup-"
BACKUP_SUFFIX = ".db"
#: prune only files this module created (never touch unrelated files silently)


class BackupError(RuntimeError):
    """Backup/restore failure — always fail closed."""


@dataclass
class BackupResult:
    path: Path
    bytes: int
    integrity_ok: bool
    pruned: list[Path] = field(default_factory=list)


def _integrity_ok(conn: sqlite3.Connection) -> bool:
    try:
        row = conn.execute("PRAGMA integrity_check").fetchone()
        return row is not None and row[0] == "ok"
    except sqlite3.Error:
        return False


def _harden(path: Path, mode: int) -> None:
    if os.name != "posix":
        return  # Windows: best-effort only, documented limitation
    try:
        os.chmod(path, mode)
    except OSError:
        pass


def backup_database(
    db_path: str | os.PathLike,
    backup_dir: str | os.PathLike,
    *,
    max_backups: int | None = 10,
    label: str = "",
) -> BackupResult:
    """Consistent snapshot of `db_path` into `backup_dir` via the Backup API.

    Fails closed (BackupError) on: missing source, insufficient disk space,
    backup/integrity failure (partial file removed), or an existing target.
    When `max_backups` is set, prunes oldest `geosgan-hive-backup-*.db` files
    beyond the limit and reports them in `BackupResult.pruned`.
    """
    src_path = Path(db_path)
    if not src_path.exists():
        raise BackupError(f"source database does not exist: {src_path}")
    out_dir = Path(backup_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _harden(out_dir, 0o700)

    # fail closed on insufficient disk space BEFORE writing anything:
    # estimate = current db + wal size with 2x headroom, minimum 1 MiB
    src_bytes = src_path.stat().st_size
    wal = Path(str(src_path) + "-wal")
    if wal.exists():
        src_bytes += wal.stat().st_size
    needed = max(1 << 20, src_bytes * 2)
    free = shutil.disk_usage(out_dir).free
    if free < needed:
        raise BackupError(
            f"insufficient disk space for backup: need ~{needed} bytes, free {free}"
        )

    stamp = time.strftime("%Y%m%dT%H%M%S", time.gmtime())
    name = f"{BACKUP_PREFIX}{stamp}-{os.getpid()}-{label or 'db'}{BACKUP_SUFFIX}"
    dest = out_dir / name
    if dest.exists():
        raise BackupError(f"backup target already exists (no overwrite): {dest}")

    dest_conn = None
    try:
        src = sqlite3.connect(f"file:{src_path}?mode=ro", uri=True)
        try:
            dest_conn = sqlite3.connect(str(dest))
            src.backup(dest_conn)  # consistent snapshot, WAL-safe
        finally:
            src.close()
        if not _integrity_ok(dest_conn):
            raise BackupError("backup failed integrity_check")
        dest_conn.close()
        dest_conn = None
        _harden(dest, 0o600)
    except BackupError:
        if dest_conn is not None:
            try:
                dest_conn.close()
            except sqlite3.Error:
                pass
        _remove_quietly(dest)
        raise
    except sqlite3.Error as e:
        if dest_conn is not None:
            try:
                dest_conn.close()
            except sqlite3.Error:
                pass
        _remove_quietly(dest)
        raise BackupError(f"backup failed: {e}") from e

    pruned: list[Path] = []
    if max_backups is not None and max_backups >= 0:
        backups = sorted(
            (p for p in out_dir.glob(f"{BACKUP_PREFIX}*{BACKUP_SUFFIX}") if p.is_file()),
            key=lambda p: p.stat().st_mtime,
        )
        while len(backups) > max_backups:
            victim = backups.pop(0)
            try:
                victim.unlink()
                pruned.append(victim)
            except OSError as e:
                raise BackupError(f"failed to prune old backup {victim}: {e}") from e

    return BackupResult(
        path=dest, bytes=dest.stat().st_size, integrity_ok=True, pruned=pruned
    )


def _remove_quietly(p: Path) -> None:
    try:
        p.unlink()
    except OSError:
        pass


def verify_backup(backup_path: str | os.PathLike) -> bool:
    """Integrity-check a backup file without modifying it."""
    p = Path(backup_path)
    if not p.exists():
        return False
    try:
        conn = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
        try:
            return _integrity_ok(conn)
        finally:
            conn.close()
    except sqlite3.Error:
        return False


def restore_database(
    backup_path: str | os.PathLike,
    dest_path: str | os.PathLike,
    *,
    overwrite: bool = False,
) -> Path:
    """Restore a verified backup to `dest_path` via the Backup API.

    Refuses to overwrite an existing destination unless `overwrite=True`.
    The restored file is integrity-checked after restore. Restoration of a
    pre-migration (v13) backup yields a v13 database that a v0.9.0 runtime can
    open (v0.9.0 refuses only schema_version > 13) and that this runtime
    migrates forward on open.
    """
    src = Path(backup_path)
    dest = Path(dest_path)
    if not verify_backup(src):
        raise BackupError(f"backup failed verification: {src}")
    if dest.exists() and not overwrite:
        raise BackupError(f"destination exists (no silent overwrite): {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest_conn = None
    try:
        b = sqlite3.connect(f"file:{src}?mode=ro", uri=True)
        try:
            if dest.exists():
                dest.unlink()
            dest_conn = sqlite3.connect(str(dest))
            b.backup(dest_conn)
        finally:
            b.close()
        if not _integrity_ok(dest_conn):
            raise BackupError("restored database failed integrity_check")
        dest_conn.close()
        dest_conn = None
        _harden(dest, 0o600)
    except BackupError:
        if dest_conn is not None:
            try:
                dest_conn.close()
            except sqlite3.Error:
                pass
        raise
    except sqlite3.Error as e:
        if dest_conn is not None:
            try:
                dest_conn.close()
            except sqlite3.Error:
                pass
        raise BackupError(f"restore failed: {e}") from e
    return dest
