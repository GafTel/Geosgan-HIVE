import json
from datetime import UTC, datetime, timedelta

import pytest

from geosgan_hive.checkpoints import CheckpointStore
from geosgan_hive.memory import MemoryActorContext, Principal, Trust
from geosgan_hive.memory.consent import SensitiveNoteRequest
from geosgan_hive.memory.retrieval import search
from geosgan_hive.memory.store import (
    MemoryDeniedError,
    MemoryDisabledError,
    MemoryLimits,
    MemoryQuotaError,
    MemoryStore,
    MemoryValidationError,
)

OWNER = MemoryActorContext.for_principal(Principal(kind="user", name="owner"))
OTHER = MemoryActorContext.for_principal(Principal(kind="user", name="other"))
OPERATOR = MemoryActorContext.for_principal(Principal(kind="operator", name="local"))


@pytest.fixture
def checkpoint(tmp_path):
    cp = CheckpointStore(str(tmp_path / "memory.db"))
    yield cp
    cp.close()


def create_record(store, text, ctx=OWNER):
    return store.create(ctx, {"content": text, "memory_type": "semantic",
                              "retention": "expiring", "expires_in_seconds": 600})


def test_transfer_export_is_scoped_and_leaves_no_partial_audit(checkpoint):
    store = MemoryStore(store=checkpoint, enabled=True)
    visible = create_record(store, "User-owned record.")
    foreign = create_record(store, "Foreign record.", OTHER)
    with pytest.raises(MemoryDeniedError):
        store.export_records(OWNER, (visible.memory_id, foreign.memory_id))
    row = checkpoint._conn.execute("SELECT COUNT(*) FROM memory_audit WHERE op='export'")
    assert row.fetchone()[0] == 0
    data = store.export_records(OWNER, (visible.memory_id,))
    entry = json.loads(data)["records"][0]
    assert entry["content"] == visible.content
    assert entry["source_digest"] == visible.integrity_sha256
    assert not {"owner", "project_id", "trust", "source_ref"}.intersection(entry)


def test_import_is_unverified_and_retry_safe(checkpoint):
    store = MemoryStore(store=checkpoint, enabled=True)
    source = create_record(store, "Portable record.")
    data = store.export_records(OWNER, (source.memory_id,))
    with pytest.raises(MemoryDeniedError):
        store.import_records(OWNER, data, owner=OWNER.principal)
    imported = store.import_records(OPERATOR, data, owner=OTHER.principal)
    assert store.import_records(OPERATOR, data, owner=OTHER.principal) == imported
    result = store.get(OTHER, imported[0])
    assert result.content == source.content and result.trust is Trust.UNVERIFIED
    assert result.owner == OTHER.principal.id and store.get(OWNER, result.memory_id) is None
    assert result.expires_at <= source.expires_at


def test_import_rejects_extra_fields_and_rolls_back_on_quota(checkpoint):
    store = MemoryStore(store=checkpoint, enabled=True,
                        limits=MemoryLimits(max_records_per_owner=1))
    first = create_record(store, "Personal record.")
    second = create_record(store, "Second record.", OTHER)
    data = store.export_records(OPERATOR, (first.memory_id, second.memory_id))
    with pytest.raises(MemoryQuotaError):
        store.import_records(OPERATOR, data, owner=OPERATOR.principal)
    assert checkpoint._conn.execute(
        "SELECT COUNT(*) FROM memories WHERE owner=?", (OPERATOR.principal.id,),
    ).fetchone()[0] == 0
    request = json.loads(data)
    request["records"][0]["trust"] = "operator_approved"
    with pytest.raises(MemoryValidationError):
        store.import_records(OPERATOR, json.dumps(request).encode(), owner=OPERATOR.principal)



def test_sensitive_notes_require_consent_and_expire_without_indexing(checkpoint):
    now = datetime.now(UTC)
    store = MemoryStore(store=checkpoint, enabled=True)
    data = {"content": "personal medical appointment", "ttl_seconds": 60}
    with pytest.raises(ValueError):
        SensitiveNoteRequest(**data)
    request = SensitiveNoteRequest(**data, consent="store-local-plaintext-until-expiry")
    with pytest.raises(MemoryDisabledError):
        store.create_sensitive(OWNER, request)
    store = MemoryStore(store=checkpoint, enabled=True, sensitive_enabled=True, clock=lambda: now)
    record = store.create_sensitive(OWNER, request)
    assert store.inspect_sensitive(OWNER, record.memory_id) == record
    assert store.inspect_sensitive(OPERATOR, record.memory_id) is None
    assert store.get(OPERATOR, record.memory_id) is None
    assert store.list(OWNER) == []
    assert search(store, OPERATOR, {"text": "medical"}).candidates == []
    with pytest.raises(MemoryDeniedError):
        store.export_records(OWNER, (record.memory_id,))
    now += timedelta(seconds=61)
    assert store.inspect_sensitive(OWNER, record.memory_id) is None
    assert checkpoint._conn.execute(
        "SELECT content FROM memories WHERE memory_id=?", (record.memory_id,),
    ).fetchone()[0] is None
    assert checkpoint._conn.execute(
        "SELECT COUNT(*) FROM memory_revisions WHERE memory_id=?", (record.memory_id,),
    ).fetchone()[0] == 0


def test_project_sharing_is_bounded_to_authorized_project(checkpoint):
    project = "proj_0123456789"
    foreign_project = "proj_1234567890"

    def member(_principal, _project):
        return "member"

    owner = MemoryActorContext.for_principal(OWNER.principal, project_role_fn=member)
    other = MemoryActorContext.for_principal(OTHER.principal, project_role_fn=member)
    store = MemoryStore(store=checkpoint, enabled=True)
    first = store.create(owner, {"content": "scope red", "memory_type": "semantic",
                                 "project_id": project})
    second = store.create(other, {"content": "scope yellow", "memory_type": "semantic",
                                  "project_id": project})
    foreign = store.create(owner, {"content": "scope green", "memory_type": "semantic",
                                   "project_id": foreign_project})
    assert {rec.memory_id for rec in store.list(owner, project_id=project)} == {
        first.memory_id, second.memory_id,
    }
    assert store.get(owner, second.memory_id) is None
    response = search(store, owner, {"text": "scope"}, project_id=project)
    assert {item.memory_id for item in response.candidates} == {first.memory_id, second.memory_id}
    assert response.diagnostics.authorized_match_count == 2
    agent = MemoryActorContext.for_principal(
        Principal(kind="agent", name="worker"), run_id="run_1", project_id=project,
        initiator=owner.principal.id, project_role_fn=member,
    )
    assert {rec.memory_id for rec in store.list(agent, project_id=project)} == {
        first.memory_id, second.memory_id,
    }
    assert store.get(agent, foreign.memory_id) is None
    with pytest.raises(MemoryDeniedError, match="trusted run scope"):
        search(store, agent, {"text": "scope"}, project_id=foreign_project)
