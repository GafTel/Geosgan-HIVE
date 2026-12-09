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
            project = await owner.post("/v1/projects", json={"title": "Private"})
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
