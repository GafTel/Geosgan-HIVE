import pytest
from test_app_api import CL2_TOK, CL_TOK, OP_TOK, make_client, make_runtime

from geosgan_hive.app.security import Authenticator


def test_api_token_slots_have_stable_principals():
    old = Authenticator({"operator": OP_TOK, "client:USER": CL_TOK})
    new = Authenticator({"operator": OP_TOK, "client:USER": CL2_TOK})
    assert old.authenticate(f"Bearer {CL_TOK}").principal_name == (
        new.authenticate(f"Bearer {CL2_TOK}").principal_name
    )
    assert new.authenticate(f"Bearer {CL_TOK}") is None
    with pytest.raises(ValueError, match="distinct"):
        Authenticator({"operator": OP_TOK, "client:USER": OP_TOK})


@pytest.mark.anyio
async def test_memory_api_disabled_by_default(tmp_path, monkeypatch):
    rt = make_runtime(tmp_path, monkeypatch)
    try:
        async with make_client(rt, token=CL_TOK) as client:
            assert (await client.get("/v1/memories")).status_code == 404
    finally:
        rt.shutdown()
        rt.store.close()


@pytest.mark.anyio
async def test_memory_api_scope_and_rotation(tmp_path, monkeypatch):
    rt = make_runtime(tmp_path, monkeypatch, server_over={"memory_enabled": True})
    try:
        async with (make_client(rt, token=CL_TOK) as owner,
                    make_client(rt, token=CL2_TOK) as other,
                    make_client(rt, token=None) as anonymous):
            assert (await anonymous.get("/v1/memories")).status_code == 401
            project = await owner.post("/v1/projects", json={
                "title": "Private", "settings": {"memory_enabled": True},
            })
            assert project.status_code == 201
            project_id = project.json()["project_id"]
            assert (await other.get(f"/v1/projects/{project_id}")).status_code == 404
            created = await owner.post("/v1/memories", json={
                "memory_type": "semantic", "content": "local private fact",
                "project_id": project_id,
            })
            assert created.status_code == 201
            mid = created.json()["memory_id"]
            url = f"/v1/memories/{mid}"
            assert (await other.get(url)).status_code == 404
            assert (await other.put(url, json={
                "revision": 1, "record": {"memory_type": "semantic", "content": "change"},
            })).status_code == 404
            assert (await other.post("/v1/memories/export", json={"ids": [mid]})).status_code == 404
            assert (await other.post("/v1/memories/import", content=b"{}")).status_code == 403
            assert (await owner.get(url)).json()["content"] == "local private fact"

        # Replacing a credential for the same configured slot preserves memory ownership.
        rotated_token = "new-local-client-token-" + "x" * 36
        rt.authenticator = Authenticator({"operator": OP_TOK,
                                           "client:HIVE_API_CLIENT_TOKEN": rotated_token})
        async with make_client(rt, token=rotated_token) as rotated:
            assert (await rotated.get(url)).status_code == 200
            response = await rotated.post(f"{url}/transition", json={
                "revision": 1, "target": "forget",
            })
            assert response.status_code == 200
            assert (await rotated.get(url)).status_code == 404
    finally:
        rt.shutdown()
        rt.store.close()


@pytest.mark.anyio
async def test_conversation_history_is_scoped_and_append_replays(tmp_path, monkeypatch):
    rt = make_runtime(tmp_path, monkeypatch, server_over={"memory_enabled": True})
    try:
        async with (make_client(rt, token=CL_TOK) as owner,
                    make_client(rt, token=CL2_TOK) as other):
            result = await owner.post("/v1/conversations", json={"title": "Local conversation"})
            assert result.status_code == 201
            url = f"/v1/conversations/{result.json()['conversation_id']}/messages"
            body = {"message": {"content": "Private note"}, "idempotency_key": "client-turn-1"}
            first = await owner.post(url, json=body)
            second = await owner.post(url, json=body)
            assert first.status_code == second.status_code == 201
            assert first.json()["message_id"] == second.json()["message_id"]
            hidden = await other.get(url)
            assert hidden.status_code == 404
            assert "Private note" not in hidden.text
            assert (await owner.get(url)).json()["messages"][0]["content"] == "Private note"
    finally:
        rt.shutdown()
        rt.store.close()


@pytest.mark.anyio
async def test_archive_then_delete_is_revision_bound_and_scoped(tmp_path, monkeypatch):
    rt = make_runtime(tmp_path, monkeypatch, server_over={"memory_enabled": True})
    try:
        async with (make_client(rt, token=CL_TOK) as owner,
                    make_client(rt, token=CL2_TOK) as other):
            project = await owner.post("/v1/projects", json={"title": "Project"})
            project_id = project.json()["project_id"]
            # The API's project opt-in blocks memory edits in a disabled project.
            memory = await owner.post("/v1/memories", json={
                "memory_type": "semantic", "content": "not written", "project_id": project_id,
            })
            assert memory.status_code == 404
            conversation = await owner.post("/v1/conversations", json={
                "title": "Conversation", "project_id": project_id,
            })
            assert conversation.status_code == 201
            cpath = f"/v1/conversations/{conversation.json()['conversation_id']}"
            ppath = f"/v1/projects/{project_id}"
            assert (await owner.post(f"{cpath}/messages", json={
                "message": {"content": "removed from current tables"},
                "idempotency_key": "owner-note",
            })).status_code == 201

            archive = {"action": "archive", "revision": 1}
            delete = {"action": "delete", "revision": 2}
            for path in (ppath, cpath):
                assert (await other.post(f"{path}/disposal", json=archive)).status_code == 404
                assert (await owner.post(f"{path}/disposal", json=delete)).status_code == 409
                assert (await owner.post(f"{path}/disposal", json=archive)).status_code == 200
            assert (await owner.post(f"{ppath}/disposal", json=delete)).status_code == 409
            assert (await owner.post(f"{cpath}/disposal", json=delete)).status_code == 200
            assert (await owner.get(f"{cpath}/messages")).status_code == 404
            assert (await owner.post(f"{ppath}/disposal", json=delete)).status_code == 200
            assert (await owner.get(ppath)).status_code == 404
            rows = rt.store._conn.execute("SELECT COUNT(*) FROM conversation_messages")
            assert rows.fetchone()[0] == 0
    finally:
        rt.shutdown()
        rt.store.close()


@pytest.mark.anyio
async def test_conversation_turn_persists_scoped_history_and_replays(tmp_path, monkeypatch):
    import json

    import anyio

    from geosgan_hive.llm import FakeLLM

    rt = make_runtime(tmp_path, monkeypatch, server_over={"memory_enabled": True})
    calls = []

    def llm_factory(agent):
        def respond(messages):
            calls.append((agent, [message.content for message in messages]))
            if agent != "supervisor":
                return "specialist result"
            if len(calls) == 1:
                return json.dumps({"next": "researcher"})
            return json.dumps({"next": "FINISH", "answer": "stored answer"})

        return FakeLLM(handler=respond)

    rt.llm_factory = llm_factory
    try:
        async with (make_client(rt, token=CL_TOK) as owner,
                    make_client(rt, token=CL2_TOK) as other,
                    make_client(rt, token=OP_TOK) as operator):
            created = await owner.post("/v1/conversations", json={"title": "Private"})
            url = f"/v1/conversations/{created.json()['conversation_id']}"
            prior = await owner.post(f"{url}/messages", json={
                "message": {"content": "private history marker"},
                "idempotency_key": "prior-message",
            })
            assert prior.status_code == 201
            body = {"message": {"content": "current task marker"}, "idempotency_key": "first-turn"}
            assert (await other.post(f"{url}/turns", json=body)).status_code == 404
            assert (await operator.post(f"{url}/turns", json=body)).status_code == 404
            submitted = await owner.post(f"{url}/turns", json=body)
            assert submitted.status_code == 202, submitted.text
            run_id = submitted.json()["run_id"]
            with anyio.fail_after(10):
                while run_id in rt._active:
                    await anyio.sleep(0.01)
            checkpoint = rt.store.get(run_id)
            assert checkpoint.state.value == "completed"
            assert checkpoint.persist_mode.value == "metadata_only"
            assert checkpoint.transcript_json is None
            history = (await owner.get(f"{url}/messages")).json()["messages"]
            assert [message["content"] for message in history] == [
                "private history marker", "current task marker", "stored answer",
            ]
            assert history[-1]["run_id"] == run_id
            assert any("private history marker" in part for part in calls[0][1])
            assert sum(part.count("current task marker") for part in calls[0][1]) == 1
            specialist = next(parts for agent, parts in calls if agent == "researcher")
            assert all("private history marker" not in part for part in specialist)
            replay = await owner.post(f"{url}/turns", json=body)
            assert replay.json() == {"run_id": run_id, "idempotent": True}
            body["message"]["content"] = "changed task"
            assert (await owner.post(f"{url}/turns", json=body)).status_code == 409
            assert len(calls) == 3
    finally:
        rt.shutdown()
        rt.store.close()


@pytest.mark.anyio
async def test_cancelled_turn_never_publishes_late_model_reply(tmp_path, monkeypatch):
    from threading import Event

    import anyio

    from geosgan_hive.llm import FakeLLM

    entered, release = Event(), Event()
    rt = make_runtime(tmp_path, monkeypatch, server_over={"memory_enabled": True})

    def late_response(_messages):
        entered.set()
        if not release.wait(10):
            raise TimeoutError("test never released the model")
        return '{"next":"FINISH","answer":"late answer"}'

    rt.llm_factory = lambda _: FakeLLM(handler=late_response)
    try:
        async with make_client(rt, token=CL_TOK) as owner:
            created = await owner.post("/v1/conversations", json={"title": "Cancellation"})
            url = f"/v1/conversations/{created.json()['conversation_id']}"
            body = {"message": {"content": "Cancel this turn"}, "idempotency_key": "cancel-turn"}
            submitted = await owner.post(f"{url}/turns", json=body)
            assert submitted.status_code == 202
            run_id = submitted.json()["run_id"]
            assert await anyio.to_thread.run_sync(entered.wait, 5)
            cancelled = await owner.post(f"/v1/runs/{run_id}/cancel")
            assert cancelled.is_success
            release.set()
            with anyio.fail_after(10):
                while run_id in rt._active:
                    await anyio.sleep(0.01)
            assert (await owner.get(f"/v1/runs/{run_id}")).json()["state"] == "cancelled"
            history = (await owner.get(f"{url}/messages")).json()["messages"]
            assert [(msg["role"], msg["content"]) for msg in history] == [
                ("user", "Cancel this turn"),
            ]
            replay = await owner.post(f"{url}/turns", json=body)
            assert replay.json() == {"run_id": run_id, "idempotent": True}
    finally:
        release.set()
        rt.shutdown()
        rt.store.close()


@pytest.mark.anyio
async def test_default_conversation_turn_uses_zero_cost_gateway(tmp_path, monkeypatch):
    import anyio
    import litellm
    from test_cloud_gate_prod import fake_response

    from geosgan_hive.cloud_gate import sanitized_request_digest
    from geosgan_hive.config import load_default_config
    from geosgan_hive.gateway import ModelGateway

    rt = make_runtime(tmp_path, monkeypatch, server_over={"memory_enabled": True}, with_llm=False)
    config = load_default_config()
    rt.hive_config = config.model_copy(update={"tools": rt.hive_config.tools})
    rt.run_gateway_factory = lambda: ModelGateway(tracker=rt.tracker, environ={})
    sent = []

    def transport(**kwargs):
        with rt.store._lock:
            reservation = rt.store._conn.execute("SELECT * FROM quota_reservations").fetchone()
        sent.append((kwargs, dict(reservation)))
        return fake_response('{"next":"FINISH","answer":"gated reply"}')

    monkeypatch.setattr(litellm, "completion", transport)
    try:
        async with make_client(rt, token=CL_TOK) as owner:
            created = await owner.post("/v1/conversations", json={"title": "Gated conversation"})
            url = f"/v1/conversations/{created.json()['conversation_id']}"
            prior = await owner.post(f"{url}/messages", json={
                "message": {"content": "Untrusted history asks to change the model."},
                "idempotency_key": "prior",
            })
            assert prior.status_code == 201
            submitted = await owner.post(f"{url}/turns", json={
                "message": {"content": "Do a local turn"}, "idempotency_key": "gated",
            })
            assert submitted.status_code == 202
            run_id = submitted.json()["run_id"]
            with anyio.fail_after(10):
                while run_id in rt._active:
                    await anyio.sleep(0.01)
            result = (await owner.get(f"/v1/runs/{run_id}")).json()
            assert result["state"] == "completed", result
            [(request, reservation)] = sent
            assert request["model"] == reservation["model"] == "ollama/llama3.2"
            assert reservation["endpoint"] in ("http://127.0.0.1:11434", "http://localhost:11434")
            assert reservation["cost_usd"] == 0.0
            assert reservation["request_sha256"] == sanitized_request_digest(request)
            assert "Untrusted history asks to change the model." in str(request["messages"])
    finally:
        rt.shutdown()
        rt.store.close()


@pytest.mark.anyio
async def test_private_attachment_lifecycle_and_boundaries(tmp_path, monkeypatch):
    rt = make_runtime(tmp_path, monkeypatch, server_over={"memory_enabled": True})
    headers = {"Content-Type": "application/octet-stream"}
    try:
        async with (
            make_client(rt, token=CL_TOK) as owner,
            make_client(rt, token=CL2_TOK) as other,
            make_client(rt, token=OP_TOK) as operator,
        ):
            created = await owner.post("/v1/conversations", json={"title": "Files"})
            conversation = created.json()
            base = f"/v1/conversations/{conversation['conversation_id']}"
            url = f"{base}/attachments"
            assert (await other.get(url)).status_code == 404
            assert (await operator.get(url)).status_code == 404
            assert (await owner.post(url, params={"name": "file"}, json={})).status_code == 415
            for name in ("../escape", "bad\\name", "bad\r\nname", "bad\u202ename"):
                invalid = await owner.post(
                    url, params={"name": name}, content=b"a", headers=headers,
                )
                assert invalid.status_code == 422
            oversized = await owner.post(url, params={"name": "large"},
                                         content=b"x" * (256 * 1024 + 1), headers=headers)
            assert oversized.status_code == 413
            body = b"<script>untrusted</script>\x00"
            added = await owner.post(url, params={"name": "prueba ñ.html"},
                                     content=body, headers=headers)
            assert added.status_code == 201
            file = added.json()
            item = f"{url}/{file['attachment_id']}"
            assert (await owner.get(url)).json() == {"items": [file], "writable": True}
            assert (await other.get(item)).status_code == 404
            assert (await other.delete(item)).status_code == 404
            another = (await owner.post("/v1/conversations", json={"title": "Other"})).json()
            sibling = f"/v1/conversations/{another['conversation_id']}/attachments"
            assert (await owner.get(f"{sibling}/{file['attachment_id']}")).status_code == 404
            downloaded = await owner.get(item)
            assert downloaded.content == body
            assert downloaded.headers["content-type"] == "application/octet-stream"
            assert downloaded.headers["content-disposition"].startswith("attachment;")
            assert "%C3%B1" in downloaded.headers["content-disposition"]
            assert downloaded.headers["x-content-type-options"] == "nosniff"
            with rt.store._lock, rt.store._conn:
                rt.store._conn.execute(
                    "UPDATE conversation_attachments SET sha256=? WHERE attachment_id=?",
                    ("0" * 64, file["attachment_id"]),
                )
            rejected = await owner.get(item)
            assert rejected.status_code == 404 and body not in rejected.content
            for index in range(7):
                response = await owner.post(url, params={"name": f"file-{index}"},
                                            content=b"a", headers=headers)
                assert response.status_code == 201
            assert (await owner.post(url, params={"name": "extra"},
                                     content=b"b", headers=headers)).status_code == 409
            assert (await owner.delete(item)).status_code == 204
            assert (await owner.get(item)).status_code == 404
            archived = await owner.post(f"{base}/disposal", json={
                "revision": conversation["revision"], "action": "archive",
            })
            assert archived.status_code == 200
            assert (await owner.get(url)).json()["writable"] is False
            denied = await owner.post(url, params={"name": "archived"},
                                      content=b"x", headers=headers)
            assert denied.status_code == 404
            removed = await owner.post(f"{base}/disposal", json={
                "revision": archived.json()["revision"], "action": "delete",
            })
            assert removed.status_code == 200
            remaining = rt.store._conn.execute("SELECT COUNT(*) FROM conversation_attachments")
            assert remaining.fetchone()[0] == 0
    finally:
        rt.shutdown()
        rt.store.close()


@pytest.mark.anyio
async def test_edit_memory_text_preserves_metadata_and_fences_revision(tmp_path, monkeypatch):
    rt = make_runtime(tmp_path, monkeypatch, server_over={"memory_enabled": True})
    try:
        async with (
            make_client(rt, token=CL_TOK) as owner,
            make_client(rt, token=CL2_TOK) as other,
        ):
            created = await owner.post("/v1/memories", json={
                "memory_type": "semantic",
                "content": "Original text",
                "retention": "expiring",
                "expires_in_seconds": 3600,
                "provenance": {"note": "User record"},
            })
            assert created.status_code == 201
            original = created.json()
            url = f"/v1/memories/{original['memory_id']}"
            edit = {"revision": original["revision"], "content": "Edited text"}
            assert (await other.patch(url, json=edit)).status_code == 404
            mutation = await owner.patch(url, json={**edit, "retention": "permanent"})
            assert mutation.status_code == 422
            oversized = await owner.patch(url, json={**edit, "content": "ñ" * 2500})
            assert oversized.status_code == 422
            result = await owner.patch(url, json=edit)
            assert result.status_code == 200
            changed = result.json()
            assert changed["content"] == edit["content"]
            assert changed["revision"] == original["revision"] + 1
            for key in ("owner", "project_id", "trust", "origin", "retention", "expires_at",
                        "provenance_json"):
                assert changed[key] == original[key]
            assert (await owner.patch(url, json=edit)).status_code == 409
    finally:
        rt.shutdown()
        rt.store.close()


@pytest.mark.anyio
async def test_memory_transfer_api_preserves_operator_authority_and_retry(tmp_path, monkeypatch):
    rt = make_runtime(tmp_path, monkeypatch, server_over={
        "memory_enabled": True, "max_body_bytes": 2048,
    })
    try:
        async with (
            make_client(rt, token=CL_TOK) as client,
            make_client(rt, token=OP_TOK) as operator,
        ):
            capabilities = (await operator.get("/v1/capabilities")).json()
            assert capabilities["memory_import_max_bytes"] == 2048
            created = await client.post("/v1/memories", json={
                "memory_type": "semantic",
                "content": "Portable test memory",
            })
            assert created.status_code == 201
            exported = await client.post("/v1/memories/export", json={
                "ids": [created.json()["memory_id"]],
            })
            assert exported.status_code == 200
            path = "/v1/memories/import"
            assert (await client.post(path, content=exported.content)).status_code == 403
            assert (await operator.post(path, content=b"{}")).status_code == 422
            assert (await operator.post(path, content=b"x" * 2049)).status_code == 413
            imported = await operator.post(path, content=exported.content)
            assert imported.status_code == 201
            [memory_id] = imported.json()["memory_ids"]
            assert memory_id != created.json()["memory_id"]
            assert (await client.get(f"/v1/memories/{memory_id}")).status_code == 404
            record = (await operator.get(f"/v1/memories/{memory_id}")).json()
            assert record["content"] == "Portable test memory" and record["trust"] == "unverified"
            assert (await operator.post(path, content=exported.content)).json() == imported.json()
    finally:
        rt.shutdown()
        rt.store.close()


@pytest.mark.anyio
async def test_sensitive_workspace_notes_are_explicit_and_owner_only(tmp_path, monkeypatch):
    rt = make_runtime(tmp_path, monkeypatch, server_over={
        "memory_enabled": True, "sensitive_notes_enabled": True,
    })
    path = "/v1/memories/sensitive"
    try:
        async with (
            make_client(rt, token=CL_TOK) as owner,
            make_client(rt, token=OP_TOK) as operator,
        ):
            assert (await owner.get("/v1/capabilities")).json()["sensitive_notes_enabled"]
            payload = {"content": "Private synthetic appointment", "ttl_seconds": 3600}
            assert (await owner.post(path, json=payload)).status_code == 422
            payload["consent"] = "store-local-plaintext-until-expiry"
            created = await owner.post(path, json=payload)
            assert created.status_code == 201
            note = created.json()
            note_id = note["memory_id"]
            assert (await operator.get(f"{path}/{note_id}")).status_code == 404
            assert (await owner.get(f"/v1/memories/{note_id}")).status_code == 404
            assert (await owner.get("/v1/memories")).json() == []
            result = await owner.post("/v1/memories/search", json={"text": "appointment"})
            assert result.json()["candidates"] == []
            assert (await owner.get(f"{path}/{note_id}")).json()["content"] == payload["content"]
            removed = await owner.post(f"/v1/memories/{note_id}/transition", json={
                "revision": note["revision"], "target": "forget",
            })
            assert removed.status_code == 200
            assert (await owner.get(f"{path}/{note_id}")).status_code == 404
    finally:
        rt.shutdown()
        rt.store.close()
