"""Bounded input for operator-reviewed memory consolidation."""

import json
import re
import sqlite3
from collections.abc import Sequence
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .contracts import MAX_CONTENT_BYTES, MEMORY_ID_PATTERN, _check_text


class RevisionRef(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    memory_id: Annotated[str, Field(pattern=MEMORY_ID_PATTERN.pattern)]
    revision: Annotated[int, Field(strict=True, ge=1)]


class ConsolidationRequest(BaseModel):
    """First revision is the destination. Other source records remain intact."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    sources: Annotated[tuple[RevisionRef, ...], Field(min_length=2, max_length=8)]
    summary: str
    disposition: Literal["combine", "resolve_conflict"]
    review_note: str

    @model_validator(mode="after")
    def validate_summary(self):
        if len({ref.memory_id for ref in self.sources}) != len(self.sources):
            raise ValueError("consolidation sources must be distinct")
        for value, limit in ((self.summary, MAX_CONTENT_BYTES), (self.review_note, 240)):
            if not _check_text(value, max_bytes=limit, what="consolidation text").strip():
                raise ValueError("consolidation text must be nonempty")
        return self


def record_consolidation_edges(
    conn: sqlite3.Connection, source_revisions: Sequence[RevisionRef],
    target_id: str, target_revision: int,
) -> None:
    """Retain the first target revision that incorporated each source revision."""
    conn.executemany(
        "INSERT INTO memory_consolidation_edges "
        "(source_id, source_revision, target_id, target_revision) VALUES (?,?,?,?) "
        "ON CONFLICT(source_id, source_revision, target_id) DO UPDATE "
        "SET target_revision=MIN(target_revision, excluded.target_revision)",
        [(source.memory_id, source.revision, target_id, target_revision)
         for source in source_revisions if source.memory_id != target_id],
    )


def backfill_consolidation_edges(conn: sqlite3.Connection) -> None:
    """Recover recognizable reviewed lineage from retained v15 revisions."""
    rows = conn.execute(
        "SELECT r.memory_id, r.revision, r.provenance_json, m.owner, m.project_id "
        "FROM memory_revisions r JOIN memories m ON m.memory_id=r.memory_id "
        "WHERE r.revision > 1 AND r.changed_by LIKE 'operator:%' "
        "AND m.origin='agent_summary' AND m.trust='unverified' "
        "AND r.content IS NOT NULL AND r.provenance_json LIKE '%\"consolidation\"%'"
    )
    for row in rows:
        try:
            candidate = json.loads(row["provenance_json"])
            signature = candidate["consolidation"]
            refs = candidate["sources"]
            if not isinstance(signature, str) or re.fullmatch(r"[a-f0-9]{64}", signature) is None:
                continue
            if (not isinstance(refs, list) or not 2 <= len(refs) <= 8
                    or any(not isinstance(ref, list) or len(ref) != 3 for ref in refs)):
                continue
            if refs[0][:2] != [row["memory_id"], row["revision"] - 1]:
                continue
            if any(not isinstance(ref[2], str) or re.fullmatch(r"[a-f0-9]{64}", ref[2]) is None
                   for ref in refs):
                continue
            sources = [RevisionRef(memory_id=ref[0], revision=ref[1]) for ref in refs[1:]]
        except (TypeError, KeyError, ValueError):
            continue
        scoped_sources = []
        for source, ref in zip(sources, refs[1:], strict=True):
            match = conn.execute(
                "SELECT 1 FROM memory_revisions r JOIN memories m ON m.memory_id=r.memory_id "
                "WHERE m.memory_id=? AND m.owner=? AND m.project_id IS ? "
                "AND r.revision=? AND r.integrity_sha256=?",
                (source.memory_id, row["owner"], row["project_id"], source.revision, ref[2]),
            ).fetchone()
            if match:
                scoped_sources.append(source)
        record_consolidation_edges(conn, scoped_sources, row["memory_id"], row["revision"])
