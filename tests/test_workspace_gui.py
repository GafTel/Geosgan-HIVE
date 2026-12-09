import pytest
from test_app_api import CL_TOK, make_client, make_runtime

from geosgan_hive.config import load_default_config
from geosgan_hive.resources import PROFILES, apply_profile


def test_resource_profile_bounds_default_and_custom_team():
    config = load_default_config()
    apply_profile(config, PROFILES["performance"], bundled=False)
    assert config.collaboration.max_parallel_agents == 1
    apply_profile(config, PROFILES["balanced"], bundled=True)
    assert config.collaboration.max_parallel_agents == 2
    apply_profile(config, PROFILES["lightweight"], bundled=True)
    assert config.collaboration.max_parallel_agents == 1
    assert {spec.limits.max_tokens for spec in (config.supervisor, *config.agents)} == {384}


@pytest.mark.anyio
async def test_gui_assets_and_resource_status_are_local(tmp_path, monkeypatch):
    rt = make_runtime(tmp_path, monkeypatch, server_over={"gui_enabled": True})
    try:
        async with (make_client(rt) as operator, make_client(rt, token=CL_TOK) as client,
                    make_client(rt, token=None) as anonymous):
            shell = await anonymous.get("/")
            assert shell.status_code == 200 and "Unlock your workspace" in shell.text
            assert "frame-ancestors 'none'" in shell.headers["content-security-policy"]
            asset = await anonymous.get("/assets/hive.js")
            assert asset.status_code == 200
            assert 'id="run-conversation"' in shell.text
            assert 'runTurn ? "turns" : "messages"' in asset.text
            assert (await anonymous.get("/v1/resources")).status_code == 401
            assert (await client.get("/v1/resources")).status_code == 403
            assert (await client.get("/v1/sources")).status_code == 403
            assert (await operator.get("/v1/resources")).json()["running"] == 0
            denied = await operator.get("/", headers={"Origin": "https://example.invalid"})
            assert denied.status_code == 403
    finally:
        rt.shutdown()
        rt.store.close()
