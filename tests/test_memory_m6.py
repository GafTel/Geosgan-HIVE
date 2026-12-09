import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from threading import Barrier

import pytest

from geosgan_hive.checkpoints import CheckpointStore
from geosgan_hive.memory import (
    LifecycleState,
    MemoryActorContext,
    MemoryOrigin,
    Principal,
    ProjectRecordInput,
    ProjectSettings,
    ProjectStore,
    Trust,
)
from geosgan_hive.memory.backup import restore_database, verify_backup
from geosgan_hive.memory.consolidation import ConsolidationRequest
from geosgan_hive.memory.store import (
    MemoryConflictError,
    MemoryCorruptionError,
    MemoryDeniedError,
    MemoryDisabledError,
    MemoryLimits,
    MemoryQuotaError,
    MemoryStore,
    MemoryValidationError,
)

OPERATOR = MemoryActorContext.for_principal(Principal(kind="operator", name="local"))
OWNER = MemoryActorContext.for_principal(Principal(kind="user", name="owner"))


@pytest.fixture
def checkpoint(tmp_path):
    store = CheckpointStore(str(tmp_path / "memory.db"))
    yield store
    store.close()


def proposal(store, second_owner=OWNER, **kwargs):
    first = store.create(OWNER, {"memory_type": "semantic", "content": "The label was amber."})
    second = store.create(second_owner, {
        "memory_type": "semantic", "content": "The replacement label is yellow.",
        "retention": "expiring", "expires_in_seconds": 600,
    })
    request = ConsolidationRequest(
        sources=tuple({"memory_id": rec.memory_id, "revision": rec.revision}
                      for rec in (first, second)),
        summary=kwargs.get("summary", "The current label is yellow."),
        disposition="resolve_conflict",
        review_note="The second record documents the replacement.",
    )
    return first, second, request


def test_consolidation_binds_review_and_preserves_provenance(checkpoint):
    store = MemoryStore(store=checkpoint, enabled=True, consolidation_enabled=True)
    first, second, request = proposal(store)
    approved = store.preview_consolidation(OPERATOR, request)
    with pytest.raises(MemoryDeniedError, match="digest"):
        store.apply_consolidation(
            OPERATOR, request.model_copy(update={"summary": "Substituted."}),
            approved_digest=approved,
        )
    other = MemoryActorContext.for_principal(Principal(kind="operator", name="other"))
    with pytest.raises(MemoryDeniedError, match="digest"):
        store.apply_consolidation(other, request, approved_digest=approved)

    result = store.apply_consolidation(OPERATOR, request, approved_digest=approved)
    assert result.memory_id == first.memory_id
    assert (result.owner, result.project_id) == (first.owner, first.project_id)
    assert result.revision == first.revision + 1
    assert result.content == request.summary
    assert result.origin is MemoryOrigin.AGENT_SUMMARY
    assert result.trust is Trust.UNVERIFIED
    assert result.expires_at == second.expires_at
    assert store.get(OWNER, second.memory_id) == second
    provenance = json.loads(result.provenance_json)
    assert provenance["sources"] == [
        [r.memory_id, r.revision, r.integrity_sha256] for r in (first, second)
    ]
    assert provenance["disposition"] == "resolve_conflict"
    rows = checkpoint._conn.execute(
        "SELECT content, changed_by FROM memory_revisions WHERE memory_id=? ORDER BY revision",
        (first.memory_id,),
    ).fetchall()
    assert [tuple(row) for row in rows] == [
        (first.content, OWNER.principal.id), (request.summary, OPERATOR.principal.id)
    ]
    with pytest.raises(MemoryConflictError):
        store.apply_consolidation(OPERATOR, request, approved_digest=approved)


def test_consolidation_fails_closed_for_scope_role_and_lifecycle(checkpoint):
    disabled = MemoryStore(store=checkpoint, enabled=True)
    _, second, request = proposal(disabled)
    with pytest.raises(MemoryDisabledError):
        disabled.preview_consolidation(OPERATOR, request)
    store = MemoryStore(store=checkpoint, enabled=True, consolidation_enabled=True)
    with pytest.raises(MemoryDeniedError):
        store.preview_consolidation(OWNER, request)
    approved = store.preview_consolidation(OPERATOR, request)
    store.transition(OWNER, second.memory_id, LifecycleState.ARCHIVED, expected_revision=1)
    with pytest.raises(MemoryConflictError):
        store.apply_consolidation(OPERATOR, request, approved_digest=approved)
    _, _, foreign = proposal(
        store, MemoryActorContext.for_principal(Principal(kind="user", name="foreign"))
    )
    with pytest.raises(MemoryDeniedError, match="scopes"):
        store.preview_consolidation(OPERATOR, foreign)


def test_edit_and_consolidation_respect_limits_atomically(checkpoint):
    store = MemoryStore(store=checkpoint, enabled=True, consolidation_enabled=True,
                        limits=MemoryLimits(max_bytes_per_owner=60))
    first, _, request = proposal(store, summary="Long summary: " + "x" * 50)
    digest = store.preview_consolidation(OPERATOR, request)
    with pytest.raises(MemoryQuotaError):
        store.apply_consolidation(OPERATOR, request, approved_digest=digest)
    with pytest.raises(MemoryQuotaError):
        store.update(OWNER, first.memory_id,
                     {"memory_type": "semantic", "content": "x" * 64}, expected_revision=1)
    with pytest.raises(MemoryValidationError, match="source_ref"):
        store.update(OWNER, first.memory_id,
                     {"memory_type": "semantic", "source_ref": "src_" + "1" * 32},
                     expected_revision=1)
    assert store.get(OWNER, first.memory_id) == first
    assert store.index_consistency()["consistent"] in (1, -1)


def test_reviewed_consolidation_has_one_winner_across_connections(checkpoint):
    store = MemoryStore(store=checkpoint, enabled=True, consolidation_enabled=True)
    first, _, request = proposal(store)
    digest = store.preview_consolidation(OPERATOR, request)
    start = Barrier(2)

    def apply():
        independent = MemoryStore(checkpoint.path, enabled=True, consolidation_enabled=True)
        try:
            start.wait(timeout=10)
            try:
                independent.apply_consolidation(OPERATOR, request, approved_digest=digest)
                return "applied"
            except MemoryConflictError:
                return "stale"
        finally:
            independent.close()

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(lambda _: apply(), range(2))) == ["applied", "stale"]
    assert store.get(OWNER, first.memory_id).revision == 2



def test_project_opt_in_and_review_bound_to_project_revision(checkpoint):
    projects = ProjectStore(store=checkpoint, enabled=True)
    project = projects.create(OWNER, ProjectRecordInput(title="Project"))
    owner = MemoryActorContext.for_principal(
        OWNER.principal, project_role_fn=projects.membership_oracle(),
    )
    store = MemoryStore(store=checkpoint, enabled=True, consolidation_enabled=True)
    records = [
        store.create(owner, {"content": text, "memory_type": "semantic",
                             "project_id": project.project_id})
        for text in ("One observation.", "Another observation.")
    ]
    request = ConsolidationRequest(
        sources=tuple({"memory_id": rec.memory_id, "revision": 1} for rec in records),
        summary="Two observations were recorded.",
        disposition="combine",
        review_note="Both records describe the same scope.",
    )
    with pytest.raises(MemoryDeniedError, match="disabled in this project"):
        store.preview_consolidation(OPERATOR, request)
    project = projects.update(
        owner, project.project_id, expected_revision=project.revision,
        settings=ProjectSettings(memory_enabled=True, consolidation_enabled=True),
    )
    digest = store.preview_consolidation(OPERATOR, request)
    projects.update(owner, project.project_id, expected_revision=project.revision, title="Renamed")
    with pytest.raises(MemoryDeniedError, match="digest"):
        store.apply_consolidation(OPERATOR, request, approved_digest=digest)


def test_summary_edits_keep_review_evidence_and_cannot_extend_source_expiry(checkpoint):
    store = MemoryStore(store=checkpoint, enabled=True, consolidation_enabled=True)
    first, second, request = proposal(store)
    approved = store.preview_consolidation(OPERATOR, request)
    result = store.apply_consolidation(OPERATOR, request, approved_digest=approved)
    edited = store.update(OWNER, first.memory_id, {
        "memory_type": "semantic",
        "content": "Edited summary.",
        "retention": "permanent",
        "provenance": {"sources": []},
    }, expected_revision=result.revision)
    assert edited.provenance_json == result.provenance_json
    assert edited.retention.value == "expiring"
    assert edited.expires_at == second.expires_at


@pytest.mark.parametrize("disposition", [LifecycleState.FORGOTTEN, LifecycleState.DELETED])
def test_source_disposal_redacts_transitive_summaries_and_preserves_prior_revisions(
    checkpoint, disposition,
):
    store = MemoryStore(store=checkpoint, enabled=True, consolidation_enabled=True)
    first, source, request = proposal(store, summary="First copy of synthetic detail.")
    first_summary = store.apply_consolidation(
        OPERATOR, request, approved_digest=store.preview_consolidation(OPERATOR, request),
    )
    second = store.create(OWNER, {"memory_type": "semantic", "content": "Independent detail."})
    request = ConsolidationRequest(
        sources=tuple({"memory_id": item.memory_id, "revision": item.revision}
                      for item in (second, first_summary)),
        summary="Second copy of synthetic detail.",
        disposition="combine",
        review_note="Synthetic evidence only.",
    )
    second_summary = store.apply_consolidation(
        OPERATOR, request, approved_digest=store.preview_consolidation(OPERATOR, request),
    )
    store.update(OWNER, second_summary.memory_id, {
        "memory_type": "semantic", "content": "An edited copy of synthetic detail.",
    }, expected_revision=second_summary.revision)

    store.transition(OWNER, source.memory_id, disposition, expected_revision=source.revision)

    for original in (first, second):
        assert store.get(OWNER, original.memory_id) is None
        redacted = store.get(OPERATOR, original.memory_id)
        assert redacted.content is None and not redacted.retrievable
        revisions = checkpoint._conn.execute(
            "SELECT content FROM memory_revisions WHERE memory_id=? ORDER BY revision",
            (original.memory_id,),
        ).fetchall()
        assert [row["content"] for row in revisions] == [original.content]
    assert store.index_consistency()["consistent"] in (1, -1)


def test_migration_recovers_reviewed_v15_lineage(tmp_path):
    path = str(tmp_path / "memory-v15.db")
    cp = CheckpointStore(path)
    try:
        memory = MemoryStore(store=cp, enabled=True, consolidation_enabled=True)
        first, source, request = proposal(memory)
        summary = memory.apply_consolidation(
            OPERATOR, request, approved_digest=memory.preview_consolidation(OPERATOR, request),
        )
        with cp._conn:
            cp._conn.execute("DROP TABLE memory_consolidation_edges")
            cp._conn.execute("UPDATE meta SET value='15' WHERE key='schema_version'")
    finally:
        cp.close()

    cp = CheckpointStore(path)
    try:
        version = cp._conn.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()
        assert version[0] == "16"
        backup, = (tmp_path / "memory-v15.db.backups").glob("*.db")
        assert verify_backup(backup)
        restored = restore_database(backup, tmp_path / "restored-v15.db")
        with closing(sqlite3.connect(restored)) as prior:
            saved_version = prior.execute("SELECT value FROM meta WHERE key='schema_version'")
            assert saved_version.fetchone()[0] == "15"
        memory = MemoryStore(store=cp, enabled=True)
        assert memory.get(OWNER, first.memory_id) == summary
        memory.transition(OWNER, source.memory_id, LifecycleState.FORGOTTEN,
                          expected_revision=source.revision)
        assert memory.get(OWNER, first.memory_id) is None
    finally:
        cp.close()


def test_corrupt_cross_scope_lineage_fails_closed(checkpoint):
    store = MemoryStore(store=checkpoint, enabled=True)
    source = store.create(OWNER, {"memory_type": "semantic", "content": "Source."})
    other = MemoryActorContext.for_principal(Principal(kind="user", name="other"))
    foreign = store.create(other, {"memory_type": "semantic", "content": "Unrelated."})
    with checkpoint._conn:
        checkpoint._conn.execute(
            "INSERT INTO memory_consolidation_edges VALUES (?,?,?,?)",
            (source.memory_id, source.revision, foreign.memory_id, 2),
        )
    with pytest.raises(MemoryCorruptionError, match="crosses a memory scope"):
        store.transition(OWNER, source.memory_id, LifecycleState.DELETED,
                         expected_revision=source.revision)
    assert store.get(OWNER, source.memory_id) == source
    assert store.get(other, foreign.memory_id) == foreign


def test_lineage_survives_revision_pruning(checkpoint):
    store = MemoryStore(store=checkpoint, enabled=True, consolidation_enabled=True,
                        limits=MemoryLimits(max_revisions_per_memory=1))
    first, source, request = proposal(store)
    summary = store.apply_consolidation(
        OPERATOR, request, approved_digest=store.preview_consolidation(OPERATOR, request),
    )
    store.update(OWNER, first.memory_id, {
        "memory_type": "semantic", "content": "An edited copy.",
    }, expected_revision=summary.revision)
    revised_source = store.update(OWNER, source.memory_id, {
        "memory_type": "semantic", "content": "Revised source.",
    }, expected_revision=source.revision)
    store.transition(OWNER, source.memory_id, LifecycleState.FORGOTTEN,
                     expected_revision=revised_source.revision)
    assert store.get(OWNER, first.memory_id) is None
