"""M1 memory lifecycle contracts (pure, no storage).

States and permitted transitions:

- ACTIVE   -> ARCHIVED, FORGOTTEN, DELETED, EXPIRED
- ARCHIVED -> FORGOTTEN, DELETED, EXPIRED
- FORGOTTEN, EXPIRED -> DELETED only
- DELETED -> terminal

Retrieval eligibility: ONLY `active` memories are eligible for ordinary
retrieval. archived / forgotten / deleted / expired are NOT retrievable.

Revision semantics: every record starts at revision 1. Every mutation MUST
carry `expected_revision == current revision` (optimistic concurrency); on
success the revision increments by exactly 1 and the integrity digest is
recomputed over the new canonical field set. A revision mismatch is a
conflict, never a silent merge.

Deletion effects (documented contract for M2+ storage; NOT implemented in M1):
- revisions: all revisions become inaccessible; the tombstone keeps id+digest
- index: FTS5/SQL index entries removed at commit time
- caches: retrieval caches invalidated on commit
- exports: previously exported copies are NOT recalled — deletion does not
  retroactively remove exported data
- audit: audit metadata (ids, digests, outcomes) is retained per audit
  retention; raw content is never stored in audit
- WAL/backups: deleted bytes may persist in SQLite WAL frames, snapshots and
  backups until compaction — secure erasure is NOT promised (M0 §E)
"""

from __future__ import annotations

from typing import Any

from .contracts import LifecycleState, integrity_digest

__all__ = [
    "DELETION_EFFECTS",
    "RETRIEVABLE_STATES",
    "LifecycleError",
    "LifecycleState",
    "check_expected_revision",
    "is_retrievable",
    "prepare_update",
    "validate_transition",
]


class LifecycleError(ValueError):
    """Invalid lifecycle transition or revision conflict."""


_TRANSITIONS: dict[LifecycleState, frozenset] = {
    LifecycleState.ACTIVE: frozenset({
        LifecycleState.ARCHIVED,
        LifecycleState.FORGOTTEN,
        LifecycleState.DELETED,
        LifecycleState.EXPIRED,
    }),
    LifecycleState.ARCHIVED: frozenset({
        LifecycleState.FORGOTTEN,
        LifecycleState.DELETED,
        LifecycleState.EXPIRED,
    }),
    LifecycleState.FORGOTTEN: frozenset({LifecycleState.DELETED}),
    LifecycleState.DELETED: frozenset(),
    LifecycleState.EXPIRED: frozenset({LifecycleState.DELETED}),
}

#: only active memories are eligible for ordinary retrieval
RETRIEVABLE_STATES = frozenset({LifecycleState.ACTIVE})

#: documented deletion effects (storage layer implements these in M2+)
DELETION_EFFECTS = (
    "revisions: all revisions become inaccessible; tombstone keeps id+digest",
    "index: FTS5/SQL index entries removed at commit",
    "caches: retrieval caches invalidated on commit",
    "exports: previously exported copies are NOT recalled",
    "audit: ids/digests/outcomes retained per audit retention; never raw content",
    "WAL/backups: deleted bytes may persist until compaction; no secure-erasure promise",
)

MIN_REVISION = 1


def validate_transition(current: LifecycleState, target: LifecycleState) -> LifecycleState:
    """Raise LifecycleError unless current -> target is permitted."""
    if not isinstance(current, LifecycleState) or not isinstance(target, LifecycleState):
        raise LifecycleError("states must be LifecycleState values")
    if target not in _TRANSITIONS[current]:
        raise LifecycleError(f"invalid lifecycle transition {current.value} -> {target.value}")
    return target


def is_retrievable(state: LifecycleState) -> bool:
    """Ordinary retrieval eligibility by state."""
    return state in RETRIEVABLE_STATES


def check_expected_revision(current_revision: int, expected_revision: int) -> None:
    """Optimistic-concurrency check: mutation must name the exact current
    revision. Mismatch -> conflict (no silent merge, no replay)."""
    if not isinstance(current_revision, int) or not isinstance(expected_revision, int):
        raise LifecycleError("revisions must be integers")
    if current_revision < MIN_REVISION:
        raise LifecycleError("current revision below minimum")
    if expected_revision != current_revision:
        raise LifecycleError(
            f"revision conflict: expected {expected_revision}, current {current_revision}"
        )


def prepare_update(
    fields: dict[str, Any],
    *,
    expected_revision: int,
    updated_at: str,
) -> dict[str, Any]:
    """Pure contract helper for a mutation: validates the revision, bumps it
    by exactly 1, stamps updated_at and recomputes the integrity digest over
    the canonical field set. Returns the new field dict (input not mutated)."""
    current = fields.get("revision")
    check_expected_revision(current, expected_revision)
    new_fields = dict(fields)
    new_fields["revision"] = current + 1
    new_fields["updated_at"] = updated_at
    new_fields["integrity_sha256"] = integrity_digest(
        {k: v for k, v in new_fields.items() if k != "integrity_sha256"}
    )
    return new_fields
