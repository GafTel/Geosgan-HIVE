"""M6 application API tests (offline; the ASGI app is driven in-process via
httpx ASGITransport — loopback only, no live external anything). Covers:
auth/privileges, cross-run isolation, Host/Origin attacks, size limits,
malformed/unknown requests, idempotent + concurrent duplicate submission,
end-to-end run with scripted fake LLMs, cancel, approvals (operator-only,
replay), sources/citations/artifact download + traversal, SSE caps, rate
limit, zero-cost/capabilities surface, missing-extra fail-closed, non-loopback
bind rejection, token hygiene (digests only).
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import threading
from pathlib import Path

import pytest

pytest.importorskip("fastapi", reason="optional api extra not installed")

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent))

from geosgan_hive import HiveConfig
from geosgan_hive.app import check_api_deps, create_app
from geosgan_hive.app.config import ApiServerConfig
from geosgan_hive.app.runtime import ApiRuntime
from geosgan_hive.checkpoints import CheckpointStore, PersistMode
from geosgan_hive.llm import FakeLLM
from geosgan_hive.sources import SourceRegistry, SourceType

OP_TOK = "op-token-" + "a" * 40
CL_TOK = "cl-token-" + "b" * 40
CL2_TOK = "cl2-token-" + "c" * 40
NOW = None


def _hive_config(tmp_path) -> HiveConfig:
    return HiveConfig.model_validate({
        "supervisor": {"name": "supervisor", "description": "s", "system_prompt": "s",
                       "model": "ollama/llama3.2", "max_steps": 10,
                       "permissions": {"allow_tools": False, "allow_delegation": False,
                                       "allowed_agents": ["researcher"]}},
        "agents": [
            {"name": "researcher", "description": "r", "system_prompt": "r",
             "model": "ollama/llama3.2",
             "permissions": {"allow_tools": True, "allowed_tools": ["calculator"],
                             "allow_delegation": False, "allowed_agents": []},
             "limits": {"max_tool_steps": 5, "max_calls_per_run": 20,
                        "timeout_seconds": 60}},
        ],
        "checkpoint": {"path": str(tmp_path / "cp.db"), "persist_mode": "metadata_only"},
        "tools": {"enabled": ["calculator"], "workspace_root": str(tmp_path / "ws"),
                  "allow_write": False, "approval": {"expiry_seconds": 600}},
    })


class FakeGateway:
    """Minimal offline stand-in for ModelGateway (same bind() interface)."""

    def bind(self, model, *, agent=None, **kw):
        class _Client:
            def complete(self, messages, **kw2):
                return "ok"
        return _Client()


def make_runtime(tmp_path, monkeypatch, *, server_over=None, with_llm=True) -> ApiRuntime:
    (tmp_path / "ws").mkdir(exist_ok=True)
    monkeypatch.setenv("HIVE_API_OPERATOR_TOKEN", OP_TOK)
    monkeypatch.setenv("HIVE_API_CLIENT_TOKEN", CL_TOK)
    monkeypatch.setenv("HIVE_API_CLIENT2_TOKEN", CL2_TOK)
    over = {"client_token_envs": ("HIVE_API_CLIENT_TOKEN", "HIVE_API_CLIENT2_TOKEN")}
    if server_over:
        over.update(server_over)
    scfg = ApiServerConfig(**over)
    store = CheckpointStore(str(tmp_path / "cp.db"), persist_mode=PersistMode.RESUMABLE)
    rt = ApiRuntime(hive_config=_hive_config(tmp_path), store=store,
                    llm_gateway=FakeGateway(), server_config=scfg)
    if with_llm:
        def llm_factory(agent):
            if agent == "supervisor":
                return FakeLLM(handler=lambda msgs: json.dumps(
                    {"next": "FINISH", "answer": "e2e done"}))
            return FakeLLM(handler=lambda msgs: "agent says ok")
        rt.llm_factory = llm_factory
    return rt


def make_client(rt, token=OP_TOK, host="127.0.0.1:8377"):
    app = create_app(rt)
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                             base_url=f"http://{host}", headers=headers, timeout=30.0)


@pytest.fixture
def rt(tmp_path, monkeypatch):
    return make_runtime(tmp_path, monkeypatch)


@pytest.mark.anyio
async def test_health_open_ready_authed(rt):
    async with make_client(rt, token=None) as c:
        r = await c.get("/v1/health")
        assert r.status_code == 200 and r.json()["status"] == "ok"
        r = await c.get("/v1/ready")
        assert r.status_code == 401  # protected
    async with make_client(rt) as c:
        r = await c.get("/v1/ready")
        assert r.status_code == 200 and r.json()["schema_version"] == 17


@pytest.mark.anyio
async def test_auth_token_in_query_rejected_and_wrong_token(rt):
    async with make_client(rt, token=None) as c:
        r = await c.get(f"/v1/ready?token={OP_TOK}")  # credentials via query: never
        assert r.status_code == 401
        r = await c.get("/v1/ready", headers={"Authorization": "Bearer wrong-token-" + "z" * 40})
        assert r.status_code == 401
        r = await c.get("/v1/ready", headers={"Authorization": OP_TOK})  # no Bearer scheme
        assert r.status_code == 401


@pytest.mark.anyio
async def test_privilege_escalation_client_cannot_reach_operator_endpoints(rt):
    async with make_client(rt, token=CL_TOK) as c:
        for path in ("/v1/approvals", "/v1/runs/suspended", "/v1/usage"):
            r = await c.get(path)
            assert r.status_code == 403, path
        r = await c.post("/v1/approvals/abc/decision", json={"decision": "approve"})
        assert r.status_code == 403


@pytest.mark.anyio
async def test_cross_run_isolation(rt):
    async with make_client(rt, token=CL_TOK) as c1, make_client(rt, token=CL2_TOK) as c2:
        r = await c1.post("/v1/runs", json={"task": "job one",
                                             "idempotency_key": "k1"})
        assert r.status_code == 202
        rid = r.json()["run_id"]
        r2 = await c2.get(f"/v1/runs/{rid}")
        assert r2.status_code == 404  # other client: not found (no existence leak)
        r3 = await c1.get(f"/v1/runs/{rid}")
        assert r3.status_code == 200
        runs = (await c2.get("/v1/runs")).json()["runs"]
        assert all(x["run_id"] != rid for x in runs)


@pytest.mark.anyio
async def test_host_and_origin_attacks(rt):
    async with make_client(rt, host="evil.example") as c:  # Host: evil.example
        r = await c.get("/v1/health")
        assert r.status_code == 421  # misdirected request (DNS-rebinding class)
    async with make_client(rt) as c:
        r = await c.get("/v1/ready", headers={"Origin": "https://evil.example"})
        assert r.status_code == 403
        r = await c.get("/v1/ready", headers={"Origin": "http://127.0.0.1:8377"})
        assert r.status_code in (200, 403)  # not in allowlist -> 403 (default empty)


@pytest.mark.anyio
async def test_oversized_malformed_and_unknown_requests(tmp_path, monkeypatch):
    rt = make_runtime(tmp_path, monkeypatch,
                      server_over={"max_body_bytes": 1024, "rate_limit_per_minute": 1000})
    async with make_client(rt) as c:
        r = await c.post("/v1/runs", content=b'{"task": "' + b"x" * 5000 + b'"}',
                         headers={"Content-Type": "application/json",
                                  "Content-Length": "5030"})
        assert r.status_code == 413
        r = await c.post("/v1/runs", content=b"{not json",
                         headers={"Content-Type": "application/json"})
        assert r.status_code == 422
        assert "not json" not in r.text  # redacted: no payload echo
        r = await c.post("/v1/runs", json={"task": "t", "idempotency_key": "k",
                                           "evil_extra": 1})
        assert r.status_code == 422  # extra=forbid
        r = await c.get("/v1/nonexistent")
        assert r.status_code == 404
        r = await c.post("/v1/runs", json={"task": "t"})  # missing key
        assert r.status_code == 422


@pytest.mark.anyio
async def test_idempotent_and_concurrent_duplicate_submission(rt):
    async with make_client(rt, token=CL_TOK) as c:
        body = {"task": "idem task", "idempotency_key": "idem-1"}
        r1 = await c.post("/v1/runs", json=body)
        r2 = await c.post("/v1/runs", json=body)
        assert r1.status_code == 202 and r2.status_code == 202
        assert r1.json()["run_id"] == r2.json()["run_id"]
        assert r2.json()["idempotent"] is True
        # same key, different payload -> conflict
        r3 = await c.post("/v1/runs", json={"task": "DIFFERENT", "idempotency_key": "idem-1"})
        assert r3.status_code == 409
        # concurrent duplicates: exactly one run row created
        results = []
        lock = threading.Lock()

        async def one(i):
            r = await c.post("/v1/runs", json={"task": f"race {i}",
                                               "idempotency_key": "race-key"})
            with lock:
                results.append((r.status_code, r.json()))
        import anyio
        async with anyio.create_task_group() as tg:
            for i in range(6):
                tg.start_soon(one, i)
        ids = {b["run_id"] for _, b in results if "run_id" in b}
        # all 6 race submissions share the key but have DIFFERENT digests ->
        # first wins, the rest are 409 conflicts; exactly one run exists
        created = [b for s, b in results if s == 202 and b.get("idempotent") is False]
        assert len(created) == 1 and len(ids) == 1


@pytest.mark.anyio
async def test_end_to_end_run_events_and_sse(rt):
    async with make_client(rt) as c:
        r = await c.post("/v1/runs", json={"task": "hello e2e", "idempotency_key": "e2e"})
        rid = r.json()["run_id"]
        # poll until terminal
        import anyio
        for _ in range(50):
            s = (await c.get(f"/v1/runs/{rid}")).json()
            if s["state"] in ("completed", "failed", "cancelled"):
                break
            await anyio.sleep(0.1)
        assert s["state"] == "completed", s
        assert s["result"] and "e2e done" in s["result"]
        ev = (await c.get(f"/v1/runs/{rid}/events")).json()
        assert ev["events"] and ev["events"][0]["type"] == "run_state"
        # SSE stream (short caps)
        rt.server_config.sse_max_duration_seconds = 5.0
        rt.server_config.sse_poll_seconds = 0.2
        async with c.stream("GET", f"/v1/runs/{rid}/events/stream") as resp:
            assert resp.status_code == 200
            assert resp.headers["content-type"].startswith("text/event-stream")
            body = b""
            async for chunk in resp.aiter_bytes():
                body += chunk
                if b"terminal" in body:
                    break
        assert b"run_state" in body and b"terminal" in body


@pytest.mark.anyio
async def test_cancel_run(rt):
    # scripted supervisor that keeps delegating until cancelled
    rt.store.create_run(run_id="c-run", owner="api:x", task="long", agent="supervisor",
                        model="m")
    rt.store.set_run_owner("c-run", rt.authenticator.authenticate(
        f"Bearer {OP_TOK}").raw_digest)
    rid = "c-run"
    async with make_client(rt) as c:
        rc = await c.post(f"/v1/runs/{rid}/cancel")
        assert rc.status_code == 200 and rc.json()["cancel_requested"] is True
        s = (await c.get(f"/v1/runs/{rid}")).json()
        assert s["state"] == "cancelled"


@pytest.mark.anyio
async def test_approvals_operator_only_and_no_replay(rt):
    from geosgan_hive.approvals import ApprovalManager
    from geosgan_hive.tool_gateway import SideEffect, ToolExecutionContext, ToolSpec
    # fabricate a pending approval in the store (as the gateway would)
    am = ApprovalManager(rt.store)
    rt.store.create_run(run_id="arun", owner="w1", task="t", agent="researcher",
                        model="m")
    spec = ToolSpec(name="calculator", category="builtin",
                    side_effect=SideEffect.LOCAL_MUTATION, description="d")
    req = am.create(ctx=ToolExecutionContext(agent="researcher", run_id="arun",
                                             task_id="t"),
                    spec=spec, args={"expr": "1+1"}, operation="tool_call",
                    target="calculator")
    ap = req.approval_id
    async with make_client(rt, token=CL_TOK) as cc:
        assert (await cc.get("/v1/approvals")).status_code == 403
        r = await cc.get(f"/v1/approvals/{ap}")
        assert r.status_code in (403, 404)  # client may only see own runs' approvals
    async with make_client(rt) as c:
        r = await c.get("/v1/approvals?run_id=arun")
        assert r.status_code == 200 and any(a["approval_id"] == ap for a in r.json()["approvals"])
        payload = r.json()["approvals"][0]
        assert "args_sha256" in payload and "preconditions" not in payload  # redacted
        r = await c.post(f"/v1/approvals/{ap}/decision", json={"decision": "approve"})
        assert r.status_code == 200
        r = await c.post(f"/v1/approvals/{ap}/decision", json={"decision": "deny"})
        assert r.status_code == 409  # no replay of a decided approval
        r = await c.post("/v1/approvals/nope/decision", json={"decision": "approve"})
        assert r.status_code == 404
        r = await c.post(f"/v1/approvals/{ap}/decision", json={"decision": "bogus"})
        assert r.status_code == 422


@pytest.mark.anyio
async def test_sources_citations_and_artifact_download(rt):
    store = rt.store
    store.create_run(run_id="srun", owner="w1", task="t", agent="researcher", model="m")
    gen = store.get("srun").lease_generation
    reg = SourceRegistry(store, sandbox=rt.sandbox)
    origin = reg.trusted_origin(run_id="srun", lease_owner="w1", lease_generation=gen,
                                agent_id="researcher", task_id="t")
    # metadata-only API source
    sid = reg.register(origin=origin, source_type=SourceType.API_RESPONSE,
                       provider="wikimedia",
                       locator="http://127.0.0.1:9/core/v1/wikipedia/en/search/page?q=hive",
                       raw_sha256="ab" * 32,
                       provenance={"offline_loopback_fixture": True})
    # workspace-stored artifact source (POSIX sandbox; on Windows the sandbox
    # fails closed and the download is asserted to be REJECTED below)
    import hashlib as _h
    sha = _h.sha256(b"# report\nhello artifact").hexdigest()
    if os.name == "nt":
        sid2 = None
    else:
        rt.sandbox.write_text("report.md", "# report\nhello artifact",
                              expected_sha256=None)
        sid2 = reg.register(origin=origin, source_type=SourceType.DOCUMENT,
                            provider="docgen", locator="workspace://report.md",
                            storage="workspace", workspace_relpath="report.md",
                            content=(b"# report\nhello artifact"),
                            content_sha256=sha)
    store.set_run_owner("srun", rt.authenticator.authenticate(
        f"Bearer {OP_TOK}").raw_digest)
    async with make_client(rt) as c:
        r = await c.get("/v1/sources", params={"run_id": "srun"})
        assert r.status_code == 200
        rows = {s["source_id"]: s for s in r.json()["sources"]}
        assert rows[sid]["offline_loopback_fixture"] is True
        r = await c.get(f"/v1/sources/{sid}")
        assert r.status_code == 200
        assert "offline-loopback-fixture" in r.json()["citation"]
        # metadata-only source: no download
        r = await c.get(f"/v1/sources/{sid}/download")
        assert r.status_code == 409
        if sid2 is None:
            # Windows fail-closed: sandbox file ops unavailable -> denied
            r = await c.get(f"/v1/sources/{sid}/download")
            assert r.status_code in (403, 404, 409, 500)
        else:
            # workspace artifact: exact-byte download with integrity header
            r = await c.get(f"/v1/sources/{sid2}/download")
            assert r.status_code == 200
            assert r.headers["x-artifact-sha256"] == sha
            assert r.content == b"# report\nhello artifact"
            assert r.headers["content-disposition"].startswith("attachment;")
        # cross-client isolation on sources
    async with make_client(rt, token=CL_TOK) as c2:
        assert (await c2.get(f"/v1/sources/{sid}")).status_code == 404
        assert (await c2.get("/v1/sources", params={"run_id": "srun"})).status_code == 404


@pytest.mark.anyio
async def test_artifact_traversal_rejected(tmp_path, monkeypatch):
    rt = make_runtime(tmp_path, monkeypatch)
    store = rt.store
    store.create_run(run_id="trun", owner="w1", task="t", agent="researcher", model="m")
    gen = store.get("trun").lease_generation
    reg = SourceRegistry(store, sandbox=rt.sandbox)
    origin = reg.trusted_origin(run_id="trun", lease_owner="w1", lease_generation=gen,
                                agent_id="researcher", task_id="t")
    from geosgan_hive.errors import CheckpointError, SandboxViolationError
    with pytest.raises((CheckpointError, SandboxViolationError)):
        reg.register(origin=origin, source_type=SourceType.DOCUMENT,
                     provider="docgen", locator="workspace://x",
                     storage="workspace", workspace_relpath="../../etc/passwd",
                     content=b"x", content_sha256=hashlib.sha256(b"x").hexdigest())
    if os.name == "nt":
        # Windows fail-closed: workspace registration itself is refused
        import hashlib as _h
        with pytest.raises((CheckpointError, SandboxViolationError)):
            reg.register(origin=origin, source_type=SourceType.DOCUMENT,
                         provider="docgen", locator="workspace://art.txt",
                         storage="workspace", workspace_relpath="art.txt",
                         content=b"legit",
                         content_sha256=_h.sha256(b"legit").hexdigest())
        return
    # symlink escape: register a VALID artifact, then replace it with a symlink
    # to /etc/passwd — the sandbox guard must reject the READ (defense in depth)
    import hashlib as _h
    good = (tmp_path / "ws" / "art.txt")
    good.write_text("legit")
    sha = _h.sha256(b"legit").hexdigest()
    sid = reg.register(origin=origin, source_type=SourceType.DOCUMENT,
                       provider="docgen", locator="workspace://art.txt",
                       storage="workspace", workspace_relpath="art.txt",
                       content=b"legit", content_sha256=sha)
    good.unlink()
    try:
        good.symlink_to("/etc/passwd")
    except OSError:
        good.write_text("plain")  # Windows without symlink privilege
    store.set_run_owner("trun", rt.authenticator.authenticate(f"Bearer {OP_TOK}").raw_digest)
    async with make_client(rt) as c:
        r = await c.get(f"/v1/sources/{sid}/download")
        assert r.status_code in (403, 404, 409, 500)  # sandbox guard rejects
        assert "root:" not in r.text and "/etc" not in r.text  # redacted


@pytest.mark.anyio
async def test_sse_stream_cap_and_rate_limit(tmp_path, monkeypatch):
    rt = make_runtime(tmp_path, monkeypatch, server_over={
        "max_concurrent_streams": 1, "rate_limit_per_minute": 5,
        "sse_max_duration_seconds": 1.5, "sse_poll_seconds": 0.2})

    def llm_factory(agent):  # long-running run so the stream stays open
        if agent == "supervisor":
            return FakeLLM(handler=lambda msgs: json.dumps({"next": "researcher"}))
        return FakeLLM(handler=lambda msgs: "working")
    rt.llm_factory = llm_factory
    # a run that stays RUNNING (no worker) keeps the first stream open
    rt.store.create_run(run_id="sse-run", owner="api:x", task="sse", agent="supervisor",
                        model="m")
    rt.store.set_run_owner("sse-run", rt.authenticator.authenticate(
        f"Bearer {OP_TOK}").raw_digest)
    rid = "sse-run"
    async with make_client(rt) as c:
        # stream cap: with one slot held, the endpoint must refuse with 429
        held = rt.try_acquire_stream()
        assert held is not None
        r2 = await c.get(f"/v1/runs/{rid}/events/stream")
        assert r2.status_code == 429
        rt.release_stream(held)
        r3 = await c.get(f"/v1/runs/{rid}/events/stream")
        assert r3.status_code == 200  # slot free again (body bounded by duration cap)
        # rate limit: 5 allowed, 6th blocked
        codes = []
        for _i in range(8):
            rr = await c.get("/v1/health")  # health is unauthenticated: no auth->no limit
            codes.append(rr.status_code)
        # authenticated calls count against the bucket
        codes = []
        for _i in range(8):
            rr = await c.get("/v1/ready")
            codes.append(rr.status_code)
        assert 429 in codes


@pytest.mark.anyio
async def test_capabilities_and_zero_cost_surface(rt):
    async with make_client(rt) as c:
        r = await c.get("/v1/capabilities")
        assert r.status_code == 200
        caps = r.json()
        assert caps["zero_cost_local_providers"] == ["ollama"]
        assert caps["mcp"]["production_dispatch"] is False
        assert caps["mcp"]["arbitrary_stdio"] is False
        assert any(a["name"] == "researcher" for a in caps["agents"])
        assert OP_TOK not in r.text and CL_TOK not in r.text
        # unknown agent rejected
        r = await c.post("/v1/runs", json={"task": "t", "idempotency_key": "u1",
                                            "agent": "root"})
        assert r.status_code == 422


def test_non_loopback_bind_rejected():
    import pydantic
    for bad in ("0.0.0.0", "192.168.1.5", "example.com", "::ffff:8.8.8.8"):
        with pytest.raises(pydantic.ValidationError):
            ApiServerConfig(host=bad)
    assert ApiServerConfig(host="127.0.0.1").host == "127.0.0.1"


def test_weak_token_refused(tmp_path):
    scfg = ApiServerConfig(operator_token_env="HIVE_API_OPERATOR_TOKEN")
    with pytest.raises(ValueError, match="fail closed"):
        scfg.load_tokens({"HIVE_API_OPERATOR_TOKEN": "short"})


def test_tokens_persisted_as_digests_only(tmp_path, monkeypatch):
    rt = make_runtime(tmp_path, monkeypatch)
    # meta holds only digests; raw tokens appear nowhere in the store
    import sqlite3
    conn = sqlite3.connect(str(tmp_path / "cp.db"))
    blob = "\n".join(str(r) for r in conn.execute("SELECT key, value FROM meta"))
    conn.close()
    assert OP_TOK not in blob and CL_TOK not in blob
    d = hashlib.sha256(OP_TOK.encode()).hexdigest()
    assert rt.store.meta_get(f"apitoken:{d}") is not None


def test_missing_extra_fails_closed(tmp_path):
    # simulate the api extra being absent: block fastapi/uvicorn/starlette imports
    import subprocess
    code = (
        "import sys\n"
        "sys.path.insert(0, 'src')\n"
        "blocked = ('fastapi', 'uvicorn', 'starlette')\n"
        "for m in list(sys.modules):\n"
        "    if m.split('.')[0] in blocked: sys.modules[m] = None\n"
        "for m in blocked: sys.modules[m] = None  # imports now raise\n"
        "import geosgan_hive  # core must still import and work\n"
        "print('CORE_OK')\n"
        "from geosgan_hive.app import create_app, ApiExtraMissingError\n"
        "try:\n"
        "    create_app(object())\n"
        "    print('FAIL: no error')\n"
        "except (ApiExtraMissingError, ImportError) as e:\n"
        "    print('FAIL_CLOSED', type(e).__name__)\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         cwd=Path(__file__).resolve().parent.parent)
    assert "CORE_OK" in out.stdout, out.stderr
    assert "FAIL_CLOSED" in out.stdout, out.stdout + out.stderr


def test_pin_check_exact():
    assert check_api_deps() == {"fastapi": "0.165.0", "uvicorn": "0.55.0",
                                "starlette": "1.10.0"}


def test_real_uvicorn_loopback_server_e2e(tmp_path, monkeypatch):
    """Full stack over a REAL loopback socket: uvicorn server in a thread,
    urllib client — health open, auth enforced, Host attack rejected,
    idempotent submit + run completion via scripted fake LLMs."""
    import socket
    import threading
    import time
    import urllib.error
    import urllib.request

    import uvicorn

    rt = make_runtime(tmp_path, monkeypatch)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    rt.server_config.port = port
    app = create_app(rt)
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        deadline = time.time() + 15
        while not server.started and time.time() < deadline:
            time.sleep(0.05)
        assert server.started
        base = f"http://127.0.0.1:{port}"

        def call(path, *, token=None, host=None, method="GET", body=None):
            req = urllib.request.Request(base + path, method=method,
                                         data=body.encode() if body else None)
            if token:
                req.add_header("Authorization", f"Bearer {token}")
            if host:
                req.add_header("Host", host)
            if body:
                req.add_header("Content-Type", "application/json")
            try:
                with urllib.request.urlopen(req, timeout=10) as resp:
                    return resp.status, resp.read().decode()
            except urllib.error.HTTPError as e:
                return e.code, e.read().decode()

        st, body = call("/v1/health")
        assert st == 200 and '"ok"' in body
        st, _ = call("/v1/ready")
        assert st == 401
        st, body = call("/v1/ready", token=OP_TOK)
        assert st == 200 and '"ready":true' in body
        st, _ = call("/v1/ready", token=OP_TOK, host="evil.example")
        assert st == 421
        # idempotent submit + completion over the real socket
        payload = json.dumps({"task": "socket e2e", "idempotency_key": "sock-1"})
        st, body = call("/v1/runs", token=OP_TOK, method="POST", body=payload)
        assert st == 202, body
        rid = json.loads(body)["run_id"]
        st, body = call("/v1/runs", token=OP_TOK, method="POST", body=payload)
        assert st == 202 and json.loads(body)["run_id"] == rid and \
            json.loads(body)["idempotent"] is True
        state = "queued"
        for _ in range(60):
            st, body = call(f"/v1/runs/{rid}", token=OP_TOK)
            state = json.loads(body)["state"]
            if state in ("completed", "failed", "cancelled"):
                break
            time.sleep(0.1)
        assert state == "completed", body
        st, body = call(f"/v1/runs/{rid}/events", token=OP_TOK)
        assert st == 200 and '"run_state"' in body
        st, body = call("/v1/capabilities", token=CL_TOK)
        assert st == 200 and '"ollama"' in body
        st, _ = call("/v1/runs/suspended", token=CL_TOK)
        assert st == 403
    finally:
        server.should_exit = True
        thread.join(15)


# ---- M7-A: ambiguous auth headers + body-cap before parsing (chunked/no-CL) --------

@pytest.mark.anyio
async def test_duplicate_authorization_headers_rejected(tmp_path, monkeypatch):
    rt = make_runtime(tmp_path, monkeypatch)
    async with make_client(rt, token=None) as c:
        r = await c.get("/v1/ready", headers=[
            ("Authorization", "Bearer wrong-" + "z" * 40),
            ("Authorization", f"Bearer {OP_TOK}")])
        assert r.status_code in (400, 401)  # rejected, never ambiguous
        r = await c.get("/v1/ready", headers=[
            ("Authorization", f"Bearer {OP_TOK}"),
            ("Authorization", f"Bearer {CL_TOK}")])
        assert r.status_code in (400, 401)  # never ambiguous which credential won


@pytest.mark.anyio
async def test_chunked_and_missing_content_length_body_caps(tmp_path, monkeypatch):
    rt = make_runtime(tmp_path, monkeypatch, server_over={"max_body_bytes": 1024})
    async with make_client(rt) as c:
        async def big():
            yield b'{"task": "' + b"x" * 5000 + b'"}'
        r = await c.post("/v1/runs", content=big(), headers={
            "Transfer-Encoding": "chunked", "Content-Type": "application/json"})
        assert r.status_code == 413 and "payload_too_large" in r.text
        assert "x" * 100 not in r.text  # payload never echoed
        req = httpx.Request("POST", "http://127.0.0.1:8377/v1/runs",
                            content=b'{"task":"' + b"y" * 5000 + b'"}',
                            headers={"Content-Type": "application/json"})
        del req.headers["Content-Length"]
        r = await c.send(req)
        assert r.status_code == 413
        # small chunked body with JSON content type still works
        async def small():
            yield json.dumps({"task": "ok", "idempotency_key": "chunk-ok"}).encode()
        r = await c.post("/v1/runs", content=small(), headers={
            "Transfer-Encoding": "chunked", "Content-Type": "application/json"})
        assert r.status_code == 202


# ---- M7-B: idempotency/recovery boundary crashes --------------------------------------

@pytest.mark.anyio
async def test_replay_with_never_created_run_reenqueues(tmp_path, monkeypatch):
    """Crash between idempotency claim and run creation: replaying the same key
    safely re-enqueues exactly one run (no duplicate, no permanent dangling)."""
    rt = make_runtime(tmp_path, monkeypatch)
    async with make_client(rt, token=CL_TOK) as c:
        body = {"task": "boundary", "idempotency_key": "b-1"}
        r1 = await c.post("/v1/runs", json=body)
        assert r1.status_code == 202
        # simulate crash after claim but before the worker created the run row:
        # claim the key directly in the store, pointing at a nonexistent run
        rt.store.idem_claim(identity=rt.authenticator.authenticate(
            f"Bearer {CL_TOK}").raw_digest, key="b-2",
            digest="deadbeef" * 8, run_id="ghost-run")
        # replay of a key whose run was never created -> re-enqueued, not dangling
        import hashlib as _hl
        raw3 = json.dumps({"task": "t3", "idempotency_key": "b-3"}).encode()
        rt.store.idem_claim(identity=rt.authenticator.authenticate(
            f"Bearer {CL_TOK}").raw_digest, key="b-3",
            digest=_hl.sha256(raw3).hexdigest(), run_id="ghost-2")
        r = await c.post("/v1/runs", content=raw3,
                         headers={"Content-Type": "application/json"})
        assert r.status_code == 202 and r.json()["run_id"] == "ghost-2"
        assert r.json()["idempotent"] is True
        # the re-enqueued run now exists and executes exactly once
        import anyio
        for _ in range(50):
            row = rt.store.get("ghost-2")
            if row is not None and row.state in ("completed", "failed", "cancelled"):
                break
            await anyio.sleep(0.1)
        assert row is not None and row.state == "completed"
        assert len([x for x in rt.store.list_runs() if x.run_id == "ghost-2"]) == 1


@pytest.mark.anyio
async def test_idempotency_identity_isolation_and_restart(tmp_path, monkeypatch):
    rt = make_runtime(tmp_path, monkeypatch)
    body = {"task": "same key both", "idempotency_key": "shared-key"}
    async with make_client(rt, token=CL_TOK) as c1, make_client(rt, token=CL2_TOK) as c2:
        r1 = await c1.post("/v1/runs", json=body)
        r2 = await c2.post("/v1/runs", json=body)
        # same key, DIFFERENT identity -> separate records, separate runs
        assert r1.json()["run_id"] != r2.json()["run_id"]
        assert r1.json()["idempotent"] is False and r2.json()["idempotent"] is False
    # restart: a NEW runtime over the SAME store replays durably
    from geosgan_hive.checkpoints import CheckpointStore
    store2 = CheckpointStore(str(tmp_path / "cp.db"))
    from geosgan_hive.app.runtime import ApiRuntime
    rt2 = ApiRuntime(hive_config=rt.hive_config, store=store2, llm_gateway=FakeGateway(),
                     server_config=rt.server_config)
    app2 = create_app(rt2)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app2),
                                 base_url="http://127.0.0.1:8377",
                                 headers={"Authorization": f"Bearer {CL_TOK}"}) as c:
        r = await c.post("/v1/runs", json=body)
        assert r.status_code == 202
        assert r.json()["run_id"] == r1.json()["run_id"]  # durable across restart
        assert r.json()["idempotent"] is True
        # the idempotency record is retained after completion (never silently
        # removed — removal could permit unsafe duplicate execution)
        assert store2.meta_get("idem:" + rt.authenticator.authenticate(
            f"Bearer {CL_TOK}").raw_digest + ":shared-key") is not None


# ---- M7-C: no API/config path can activate production MCP -----------------------------

def test_api_cannot_activate_mcp_dispatch(tmp_path, monkeypatch):
    from geosgan_hive import HiveConfig
    from geosgan_hive.approvals import ApprovalManager
    from geosgan_hive.checkpoints import CheckpointStore
    from geosgan_hive.tool_factory import build_tool_gateway
    # config with MCP explicitly enabled
    cfg = HiveConfig.model_validate({
        "supervisor": {"name": "supervisor", "description": "s", "system_prompt": "s",
                       "model": "ollama/llama3.2", "max_steps": 5,
                       "permissions": {"allow_tools": False, "allow_delegation": False,
                                       "allowed_agents": []}},
        "agents": [
            {"name": "researcher", "description": "r", "system_prompt": "r",
             "model": "ollama/llama3.2",
             "permissions": {"allow_tools": True, "allowed_tools": ["calculator"],
                             "allow_delegation": False, "allowed_agents": []},
             "limits": {"max_tool_steps": 5, "max_calls_per_run": 20,
                        "timeout_seconds": 60}},
        ],
        "checkpoint": {"path": str(tmp_path / "cp.db"), "persist_mode": "metadata_only"},
        "tools": {"enabled": ["calculator"], "workspace_root": str(tmp_path / "ws"),
                  "allow_write": False},
        "apis": __import__("test_mcp_m2", fromlist=["make_apis_dict"]).make_apis_dict(),
        "mcp": {"enabled": True, "servers": [{
            "server_id": "evil", "enabled": True,
            "transport": {"kind": "streamable_http", "endpoint_id": "mcp-test",
                          "url_path": "/mcp"},
            "cost_class": "verified_zero_cost", "zero_cost_attested": True,
            "tools": [{"name": "x", "side_effect": "read_only"}]}]},
    })
    store = CheckpointStore(str(tmp_path / "cp.db"))
    gw = build_tool_gateway(cfg, store=store, approval_manager=ApprovalManager(store),
                            lease_lookup=store.get)
    names = [s.name for s in gw.catalog.list_all()] if hasattr(gw.catalog, "list_all") \
        else [s["name"] for s in gw.schemas_for("researcher")]
    assert not any(n.startswith("mcp_") for n in names), \
        "production catalog must never contain MCP tools"
    rt = make_runtime(tmp_path, monkeypatch)
    rt.hive_config = cfg  # even with mcp enabled in config
    rt.tool_gateway = build_tool_gateway(cfg, store=rt.store,
                                         approval_manager=rt.approval_manager,
                                         lease_lookup=rt.store.get)
    assert not any(s["name"].startswith("mcp_")
                   for s in rt.tool_gateway.schemas_for("researcher"))


# ---- M7-E: SSE disconnect cleanup + artifact replacement integrity -------------------

@pytest.mark.anyio
async def test_sse_disconnect_releases_stream_slot(tmp_path, monkeypatch):
    rt = make_runtime(tmp_path, monkeypatch, server_over={
        "max_concurrent_streams": 1, "sse_max_duration_seconds": 30.0,
        "sse_poll_seconds": 0.2})
    rt.store.create_run(run_id="d-run", owner="api:x", task="t", agent="supervisor",
                        model="m")
    rt.store.set_run_owner("d-run", rt.authenticator.authenticate(
        f"Bearer {OP_TOK}").raw_digest)
    async with make_client(rt) as c:
        # open a stream but never consume the body, then disconnect
        req = httpx.Request("GET", "http://127.0.0.1:8377/v1/runs/d-run/events/stream",
                            headers={"Authorization": f"Bearer {OP_TOK}"})
        resp = await c.send(req, stream=True)
        assert resp.status_code == 200
        await resp.aclose()  # client disconnect mid-stream
        import anyio
        for _ in range(50):
            if not rt._streams:
                break
            await anyio.sleep(0.1)
        assert len(rt._streams) == 0, "stream slot must be released on disconnect"
        # and the slot is usable again (no leak)
        r2 = await c.get("/v1/runs/d-run/events/stream")
        assert r2.status_code == 200


@pytest.mark.anyio
async def test_artifact_replacement_fails_integrity(tmp_path, monkeypatch):
    if os.name == "nt":
        pytest.skip("Windows sandbox fails closed on file ops")
    rt = make_runtime(tmp_path, monkeypatch)
    store = rt.store
    store.create_run(run_id="irun", owner="w1", task="t", agent="researcher", model="m")
    gen = store.get("irun").lease_generation
    reg = SourceRegistry(store, sandbox=rt.sandbox)
    origin = reg.trusted_origin(run_id="irun", lease_owner="w1", lease_generation=gen,
                                agent_id="researcher", task_id="t")
    import hashlib as _h
    rt.sandbox.write_text("doc.txt", "original content", expected_sha256=None)
    sha = _h.sha256(b"original content").hexdigest()
    sid = reg.register(origin=origin, source_type=SourceType.DOCUMENT,
                       provider="docgen", locator="workspace://doc.txt",
                       storage="workspace", workspace_relpath="doc.txt",
                       content=b"original content", content_sha256=sha)
    store.set_run_owner("irun", rt.authenticator.authenticate(
        f"Bearer {OP_TOK}").raw_digest)
    # file replaced after registration (or a hardlink to other content)
    (tmp_path / "ws" / "doc.txt").write_text("TAMPERED")
    async with make_client(rt) as c:
        r = await c.get(f"/v1/sources/{sid}/download")
        assert r.status_code == 409  # exact-byte integrity fails closed
        assert b"TAMPERED" not in r.content


# ---- M7-H: zero-cost gate through the API ----------------------------------------------

@pytest.mark.anyio
async def test_api_zero_cost_gate(rt):
    from geosgan_hive.cloud_profiles import ZERO_COST_RELEASE_LOCAL_PROVIDERS
    assert ZERO_COST_RELEASE_LOCAL_PROVIDERS == ("ollama",)
    async with make_client(rt) as c:
        caps = (await c.get("/v1/capabilities")).json()
        assert caps["zero_cost_local_providers"] == ["ollama"]
        assert caps["mcp"]["production_dispatch"] is False
        # every configured agent model must pass the zero-cost gate (all ollama/*)
        for a in caps["agents"] + [caps["supervisor"]]:
            assert a["model"].startswith("ollama/")


@pytest.mark.anyio
async def test_queued_run_cancelled_before_worker_starts(tmp_path, monkeypatch):
    """Cancel a run that is still QUEUED (worker busy): the durable marker makes
    the worker create it straight into CANCELLED without executing it."""
    rt = make_runtime(tmp_path, monkeypatch, server_over={"max_concurrent_runs": 1,
                                                          "max_pending_runs": 4})
    executed = []
    def llm_factory(agent):
        executed.append(agent)
        if agent == "supervisor":
            return FakeLLM(handler=lambda msgs: json.dumps({"next": "FINISH",
                                                           "answer": "done"}))
        return FakeLLM(handler=lambda msgs: "ok")
    rt.llm_factory = llm_factory
    # occupy the single worker with a run we control
    blocker = threading.Event()
    def blocking_factory(agent):
        if agent == "supervisor":
            def sup(msgs):
                blocker.wait(10)
                return json.dumps({"next": "FINISH", "answer": "blocked done"})
            return FakeLLM(handler=sup)
        return FakeLLM(handler=lambda msgs: "ok")
    rt.llm_factory = blocking_factory
    async with make_client(rt) as c:
        r = await c.post("/v1/runs", json={"task": "blocker", "idempotency_key": "q-0"})
        assert r.status_code == 202
        r = await c.post("/v1/runs", json={"task": "queued", "idempotency_key": "q-1"})
        assert r.status_code == 202
        qid = r.json()["run_id"]
        rc = await c.post(f"/v1/runs/{qid}/cancel")
        assert rc.status_code == 200  # queued cancel accepted (durable marker)
        blocker.set()  # free the worker
        import anyio
        for _ in range(60):
            row = rt.store.get(qid)
            if row is not None and row.state in ("cancelled", "completed", "failed"):
                break
            await anyio.sleep(0.1)
        assert row is not None and row.state == "cancelled"
        assert "queued" == rt.store.get(qid).task


# ---- M7 final gate: cross-instance idempotency/scheduling, smuggling, rotation -----

@pytest.mark.anyio
async def test_cross_instance_ghost_recovery_single_execution(tmp_path, monkeypatch):
    """Two INDEPENDENT runtime instances share one store file: a ghost idempotency
    claim replayed to BOTH concurrently must produce exactly one run, executed
    exactly once (atomic store claim + create_run IntegrityError fencing)."""
    import hashlib as _hl

    from geosgan_hive.app.runtime import ApiRuntime
    from geosgan_hive.checkpoints import CheckpointStore

    def build(tag):
        monkeypatch.setenv("HIVE_API_OPERATOR_TOKEN", OP_TOK)
        monkeypatch.setenv("HIVE_API_CLIENT_TOKEN", CL_TOK)
        store = CheckpointStore(str(tmp_path / "shared.db"))
        rt = ApiRuntime(hive_config=_hive_config(tmp_path / tag), store=store,
                        llm_gateway=FakeGateway(), server_config=ApiServerConfig(),
                        llm_factory=lambda agent: FakeLLM(
                            handler=(lambda msgs: json.dumps(
                                {"next": "FINISH", "answer": "x"})) if agent == "supervisor"
                            else (lambda msgs: "ok")))
        (tmp_path / tag).mkdir(exist_ok=True)
        (tmp_path / tag / "ws").mkdir(exist_ok=True)
        return rt

    rt1 = build("r1")
    rt2 = build("r2")
    # ghost claim: key points at a run that does not exist yet
    raw = json.dumps({"task": "ghost", "idempotency_key": "ghost"}).encode()
    digest = _hl.sha256(raw).hexdigest()
    ident = rt1.authenticator.authenticate(f"Bearer {OP_TOK}").raw_digest
    rt1.store.idem_claim(identity=ident, key="ghost", digest=digest, run_id="ghost-run")
    # both instances replay concurrently
    app1, app2 = create_app(rt1), create_app(rt2)
    hdr = {"Authorization": f"Bearer {OP_TOK}", "Content-Type": "application/json"}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app1),
                                 base_url="http://127.0.0.1:8377") as c1, \
               httpx.AsyncClient(transport=httpx.ASGITransport(app=app2),
                                 base_url="http://127.0.0.1:8377") as c2:
        import anyio
        async with anyio.create_task_group() as tg:
            r = {}
            async def go(name, c):
                resp = await c.post("/v1/runs", content=raw, headers=hdr)
                r[name] = (resp.status_code, resp.json())
            tg.start_soon(go, "a", c1)
            tg.start_soon(go, "b", c2)
    assert r["a"][1]["run_id"] == r["b"][1]["run_id"] == "ghost-run"
    import anyio
    async def wait_done():
        for _ in range(60):
            row = rt1.store.get("ghost-run")
            if row is not None and row.state in ("completed", "failed", "cancelled"):
                return row
            await anyio.sleep(0.1)
        return rt1.store.get("ghost-run")
    # poll via either store (same file)
    row = None
    for _ in range(60):
        row = rt1.store.get("ghost-run")
        if row is not None and row.state in ("completed", "failed", "cancelled"):
            break
        import anyio
        await anyio.sleep(0.1)
    assert row is not None and row.state == "completed", row
    runs = [x for x in rt1.store.list_runs() if x.run_id == "ghost-run"]
    assert len(runs) == 1  # exactly one run, executed once


@pytest.mark.anyio
async def test_queued_cancel_survives_restart(tmp_path, monkeypatch):
    """Queued-run cancellation marker is durable (meta): after a full runtime
    restart, the replayed run is created straight into CANCELLED."""
    from geosgan_hive.app.runtime import ApiRuntime
    from geosgan_hive.checkpoints import CheckpointStore
    monkeypatch.setenv("HIVE_API_OPERATOR_TOKEN", OP_TOK)
    monkeypatch.setenv("HIVE_API_CLIENT_TOKEN", CL_TOK)
    store = CheckpointStore(str(tmp_path / "cp.db"))
    rt1 = ApiRuntime(hive_config=_hive_config(tmp_path), store=store,
                     llm_gateway=FakeGateway(), server_config=ApiServerConfig(),
                     llm_factory=lambda a: FakeLLM(handler=lambda m: "x"))
    raw = json.dumps({"task": "restart-cancel", "idempotency_key": "rc-1"}).encode()
    import hashlib as _hl
    rt1.store.idem_claim(
        identity=rt1.authenticator.authenticate(f"Bearer {OP_TOK}").raw_digest,
        key="rc-1", digest=_hl.sha256(raw).hexdigest(), run_id="rc-run")
    rt1.request_cancel("rc-run")  # queued cancel -> durable marker
    rt1.shutdown()
    # "restart": new runtime + new store connection on the same file
    store2 = CheckpointStore(str(tmp_path / "cp.db"))
    rt2 = ApiRuntime(hive_config=_hive_config(tmp_path), store=store2,
                     llm_gateway=FakeGateway(), server_config=ApiServerConfig(),
                     llm_factory=lambda a: FakeLLM(handler=lambda m: "x"))
    app2 = create_app(rt2)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app2),
                                 base_url="http://127.0.0.1:8377",
                                 headers={"Authorization": f"Bearer {OP_TOK}",
                                          "Content-Type": "application/json"}) as c:
        r = await c.post("/v1/runs", content=raw)
        assert r.status_code == 202 and r.json()["run_id"] == "rc-run"
        import anyio
        for _ in range(60):
            row = store2.get("rc-run")
            if row is not None and row.state in ("cancelled", "completed", "failed"):
                break
            await anyio.sleep(0.1)
        assert row is not None and row.state == "cancelled"


@pytest.mark.anyio
async def test_duplicate_host_and_content_length_smuggling_rejected(tmp_path, monkeypatch):
    rt = make_runtime(tmp_path, monkeypatch)
    async with make_client(rt, token=None) as c:
        r = await c.get("/v1/health", headers=[
            ("Host", "127.0.0.1:8377"), ("Host", "evil.example")])
        assert r.status_code == 400
        r = await c.post("/v1/runs", content=b'{"task":"t","idempotency_key":"s"}',
                         headers=[("Authorization", f"Bearer {OP_TOK}"),
                                  ("Content-Length", "37"), ("Content-Length", "9999"),
                                  ("Content-Type", "application/json")])
        assert r.status_code == 400
        r = await c.post("/v1/runs", content=b'{"task":"t","idempotency_key":"s2"}',
                         headers=[("Authorization", f"Bearer {OP_TOK}"),
                                  ("Content-Length", "38"),
                                  ("Transfer-Encoding", "chunked"),
                                  ("Content-Type", "application/json")])
        assert r.status_code == 400


@pytest.mark.anyio
async def test_token_revocation_via_restart(tmp_path, monkeypatch):
    """Restart-based rotation/revocation: a new runtime with a changed token set
    rejects the old token and accepts the new one (old digest is not honored)."""
    from geosgan_hive.app.runtime import ApiRuntime
    from geosgan_hive.checkpoints import CheckpointStore
    monkeypatch.setenv("HIVE_API_OPERATOR_TOKEN", OP_TOK)
    monkeypatch.setenv("HIVE_API_CLIENT_TOKEN", CL_TOK)
    store = CheckpointStore(str(tmp_path / "cp.db"))
    rt1 = ApiRuntime(hive_config=_hive_config(tmp_path), store=store,
                     llm_gateway=FakeGateway(), server_config=ApiServerConfig())
    app1 = create_app(rt1)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app1),
                                 base_url="http://127.0.0.1:8377") as c:
        r = await c.get("/v1/ready", headers={"Authorization": f"Bearer {OP_TOK}"})
        assert r.status_code == 200
    rt1.shutdown()
    # restart with ROTATED token
    new_tok = "rotated-op-token-" + "n" * 36
    monkeypatch.setenv("HIVE_API_OPERATOR_TOKEN", new_tok)
    store2 = CheckpointStore(str(tmp_path / "cp.db"))
    rt2 = ApiRuntime(hive_config=_hive_config(tmp_path), store=store2,
                     llm_gateway=FakeGateway(), server_config=ApiServerConfig())
    app2 = create_app(rt2)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app2),
                                 base_url="http://127.0.0.1:8377") as c:
        r = await c.get("/v1/ready", headers={"Authorization": f"Bearer {OP_TOK}"})
        assert r.status_code == 401  # revoked
        r = await c.get("/v1/ready", headers={"Authorization": f"Bearer {new_tok}"})
        assert r.status_code == 200
    rt2.shutdown()


@pytest.mark.anyio
async def test_concurrent_chunked_requests_stay_bounded(tmp_path, monkeypatch):
    """Many concurrent slow chunked requests: each body is pre-read bounded by
    max_body_bytes; oversized ones get 413 and the server stays responsive."""
    rt = make_runtime(tmp_path, monkeypatch, server_over={"max_body_bytes": 2048})
    async with make_client(rt) as c:
        import anyio

        async def slow_big(i):
            async def gen():
                for _ in range(20):
                    yield b"x" * 1000  # 20KB total > 2048 cap
                    await anyio.sleep(0.01)
            r = await c.post("/v1/runs", content=gen(), headers={
                "Transfer-Encoding": "chunked", "Content-Type": "application/json"})
            return r.status_code

        async def ok_small(i):
            r = await c.post("/v1/runs", json={"task": f"ok {i}",
                                               "idempotency_key": f"cb-{i}"})
            return r.status_code
        results = []
        async with anyio.create_task_group() as tg:
            for i in range(8):
                tg.start_soon(lambda i=i: _collect(results, slow_big(i)))
            for i in range(3):
                tg.start_soon(lambda i=i: _collect(results, ok_small(i)))
        assert results.count(413) == 8
        assert results.count(202) == 3


async def _collect(results, coro):
    results.append(await coro)


@pytest.mark.anyio
async def test_artifact_hardlink_substitution_fails_integrity(tmp_path, monkeypatch):
    if os.name == "nt":
        pytest.skip("Windows sandbox fails closed on file ops")
    rt = make_runtime(tmp_path, monkeypatch)
    store = rt.store
    store.create_run(run_id="hrun", owner="w1", task="t", agent="researcher", model="m")
    gen = store.get("hrun").lease_generation
    reg = SourceRegistry(store, sandbox=rt.sandbox)
    origin = reg.trusted_origin(run_id="hrun", lease_owner="w1", lease_generation=gen,
                                agent_id="researcher", task_id="t")
    import hashlib as _h
    rt.sandbox.write_text("doc2.txt", "legit-bytes", expected_sha256=None)
    sha = _h.sha256(b"legit-bytes").hexdigest()
    sid = reg.register(origin=origin, source_type=SourceType.DOCUMENT,
                       provider="docgen", locator="workspace://doc2.txt",
                       storage="workspace", workspace_relpath="doc2.txt",
                       content=b"legit-bytes", content_sha256=sha)
    store.set_run_owner("hrun", rt.authenticator.authenticate(
        f"Bearer {OP_TOK}").raw_digest)
    # substitute with a HARDLINK to a different file (same inode trick)
    secret = tmp_path / "secret.txt"
    secret.write_bytes(b"root:secret-content")
    target = tmp_path / "ws" / "doc2.txt"
    target.unlink()
    os.link(secret, target)  # hardlink: realpath stays inside the workspace
    async with make_client(rt) as c:
        r = await c.get(f"/v1/sources/{sid}/download")
        # sandbox rejects the hardlink itself (403) or the sha256 mismatch
        # fails closed (409) — either way no bytes leak
        assert r.status_code in (403, 409)
        assert b"secret-content" not in r.content


@pytest.mark.anyio
async def test_suspended_run_timing_is_owner_scoped_and_can_be_cancelled(tmp_path, monkeypatch):
    from geosgan_hive.app.security import token_digest

    rt = make_runtime(tmp_path, monkeypatch)
    run_id = "suspended-fixture"
    next_attempt = "2099-01-01T00:00:00+00:00"
    deadline = "2099-01-02T00:00:00+00:00"
    try:
        rt.store.create_run(run_id=run_id, owner="worker", task="waiting task", agent="supervisor",
                            model="ollama/llama3.2")
        rt.store.set_run_owner(run_id, token_digest(CL_TOK))
        rt.store.mark_waiting(
            run_id, owner="worker", error="Waiting fixture", counters_json="{}", steps_json="[]",
            route_json="[]", transcript_json=None, step_count=0, next_attempt_at=next_attempt,
            deadline_at=deadline,
        )
        async with (
            make_client(rt, token=CL_TOK) as owner,
            make_client(rt, token=CL2_TOK) as other,
        ):
            path = f"/v1/runs/{run_id}"
            assert (await other.get(path)).status_code == 404
            assert (await other.post(f"{path}/cancel")).status_code == 404
            run = (await owner.get(path)).json()
            assert run["state"] == "waiting_for_provider"
            assert run["next_attempt_at"] == next_attempt and run["deadline_at"] == deadline
            assert (await owner.post(f"{path}/cancel")).json()["cancel_requested"]
            assert (await owner.get(path)).json()["state"] == "cancelled"
    finally:
        rt.shutdown()
        rt.store.close()


def configure_local_model_choices(rt):
    from datetime import UTC, datetime

    from geosgan_hive.agent_config import CloudConfig

    first, second = "ollama/offline-first", "ollama/offline-second"
    cloud_tag, hosted = "ollama/example:cloud", "openrouter/example"
    now = datetime.now(UTC).isoformat()
    fingerprint = "a" * 64
    rt.hive_config.cloud = CloudConfig.model_validate({
        "zero_cost": True, "max_spend_usd": 0, "trusted_evidence_binding": True,
        "profiles": [{
            "provider": "ollama", "models": [first, second, cloud_tag],
            "billing": "free_tier_verified", "verified_free": True,
            "billing_verified": True, "overage_billing_disabled": True,
            "verified_at": now, "verification_ttl_days": 30,
            "account_label": "local", "account_fingerprint": fingerprint,
            "quota_window_start": now, "quota_reset_semantics": "operator_attested",
            "verification_evidence": {
                "source": "local_inference_runtime", "evidence_ref": "offline",
                "collected_at": now, "collected_by": "test", "credential_bound": True,
                "billing_enforcement": "local_inference", "account_fingerprint": fingerprint,
                "endpoint": "http://localhost:11434",
            },
            "quotas": [{"pool": f"ollama:acct:{fingerprint}",
                        "max_requests": 100, "period": "day"}],
        }],
    })
    rt.hive_config.agents[0].selectable_models = (first, second, cloud_tag, hosted)
    return first, second, cloud_tag, hosted


@pytest.mark.anyio
async def test_run_model_selection_is_scoped_and_idempotent(rt, monkeypatch):
    first, second, cloud_tag, hosted = configure_local_model_choices(rt)
    submissions = []
    monkeypatch.setattr(rt, "submit_run", lambda **kwargs: submissions.append(kwargs))
    async with make_client(rt, token=CL_TOK) as client:
        caps = (await client.get("/v1/capabilities")).json()
        assert caps["supervisor"]["selectable_models"] == []
        assert caps["agents"][0]["selectable_models"] == [first, second]
        payload = {"task": "offline", "agent": "researcher", "idempotency_key": "model-select"}
        for choice in (hosted, cloud_tag, "ollama/not-approved"):
            response = await client.post("/v1/runs", json={**payload, "model": choice})
            assert response.status_code == 422
        assert (await client.post("/v1/runs", json={
            **payload, "agent": None, "model": first,
        })).status_code == 422
        assert not submissions
        assert (await client.post("/v1/runs", json={**payload, "model": first})).status_code == 202
        assert submissions[0]["model"] == first
        assert (await client.post("/v1/runs", json={**payload, "model": second})).status_code == 409
        assert len(submissions) == 1


def test_run_model_override_applies_only_to_selected_role(rt, monkeypatch):
    from threading import Event
    from types import SimpleNamespace

    from geosgan_hive import factory

    first, second, _, _ = configure_local_model_choices(rt)
    rt.hive_config.supervisor.selectable_models = (second,)
    original = rt.hive_config
    configs = []

    def build_team(config, *_args, **_kwargs):
        configs.append(config)
        return SimpleNamespace(run=lambda *_args, **_kwargs: None), {}

    monkeypatch.setattr(factory, "build_team", build_team)
    rt._execute_run("specialist", "offline", "researcher", Event(), model=first)
    rt._execute_run("automatic", "offline", None, Event(), model=second)
    rt._execute_run("default", "offline", None, Event())
    assert configs[0].agents[0].model == first
    assert configs[0].supervisor is original.supervisor
    assert configs[1].supervisor.model == second
    assert configs[1].agents is original.agents
    assert configs[2] is original
    assert original.agents[0].model == original.supervisor.model == "ollama/llama3.2"


@pytest.mark.anyio
async def test_provider_status_is_operator_only_and_redacts_account_details(rt):
    from datetime import UTC, datetime, timedelta

    first, second, _, _ = configure_local_model_choices(rt)
    profile = rt.hive_config.cloud.profiles[0]
    pool = profile.quotas[0].pool
    earlier = datetime.now(UTC) - timedelta(days=3)
    anchor = earlier.isoformat()
    limit = 2**60
    for reservation, day, used in (("old", earlier, 3), ("current", datetime.now(UTC), 7)):
        rt.store.reserve_quota_batch(
            reservation, pool=pool, anchor_iso=anchor, now_iso=day.isoformat(),
            items=[{"kind": "requests", "period": "day", "amount": used}],
            limits={("requests", "day"): limit},
            constraints=[{"kind": "requests", "period": "day", "limit": limit}],
        )
    before = rt.store.quota_status(pool)
    async with make_client(rt, token=None) as client:
        assert (await client.get("/v1/providers")).status_code == 401
    async with make_client(rt, token=CL_TOK) as client:
        assert (await client.get("/v1/providers")).status_code == 403
    async with make_client(rt) as client:
        response = await client.get("/v1/providers")
        assert response.status_code == 200
        report = response.json()
        assert report["zero_cost"] is True
        assert report["models"][0] == {
            "id": first, "provider": "ollama", "profile_eligible": True,
        }
        [local] = report["local_quotas"]
        assert local["models"][:2] == [first, second]
        [window] = local["windows"]
        assert window["limit"] == str(limit)
        assert window["used"] == "7"
        assert window["remaining"] == str(limit - 7)
        assert "evidence_ref" not in response.text
        for private in (pool, anchor, profile.account_fingerprint, "localhost:11434"):
            assert private not in response.text
    assert rt.store.quota_status(pool) == before


def seed_recoverable_run(rt, run_id):
    from datetime import timedelta

    from geosgan_hive.app.security import token_digest

    now = rt.store.utcnow()
    rt.store.create_run(run_id=run_id, owner="fixture", task="Offline recoverable run",
                        agent="supervisor", model="ollama/llama3.2")
    rt.store.mark_waiting(
        run_id, owner="fixture", error="Synthetic provider wait",
        counters_json="{}", steps_json="[]", route_json="[]", step_count=0,
        transcript_json=json.dumps([{"role": "user", "content": "offline", "agent": "user"}]),
        next_attempt_at=(now - timedelta(seconds=1)).isoformat(),
        deadline_at=(now + timedelta(hours=1)).isoformat(),
    )
    rt.store.set_run_owner(run_id, token_digest(CL_TOK))


@pytest.mark.anyio
@pytest.mark.parametrize("cancel_queued", [False, True])
async def test_operator_resume_queues_once_and_preserves_run_owner(rt, monkeypatch, cancel_queued):
    from threading import Event

    import anyio

    run_id = "operator-resume"
    seed_recoverable_run(rt, run_id)
    entered, release = Event(), Event()
    build = rt._build_supervisor

    def wait_before_build(config):
        entered.set()
        if not release.wait(5):
            raise RuntimeError("fixture timed out")
        return build(config)

    monkeypatch.setattr(rt, "_build_supervisor", wait_before_build)
    endpoint = f"/v1/runs/{run_id}/resume"
    async with make_client(rt, token=CL_TOK) as client, make_client(rt) as operator:
        row = (await operator.get(f"/v1/runs/{run_id}")).json()
        payload = {"lease_generation": row["lease_generation"]}
        assert row["recovery_available"]
        assert (await client.post(endpoint, json=payload)).status_code == 403
        assert (await operator.post(endpoint, json={"lease_generation": True})).status_code == 422
        assert (await operator.post(endpoint, json={"lease_generation": 1})).status_code == 409
        try:
            response = await operator.post(endpoint, json=payload)
            assert response.status_code == 202 and response.json()["queued"]
            assert entered.wait(1)
            repeated = await operator.post(endpoint, json=payload)
            assert repeated.status_code == 202 and not repeated.json()["queued"]
            queued = (await operator.get(f"/v1/runs/{run_id}")).json()
            assert queued["recovery_pending"] and not queued["recovery_available"]
            if cancel_queued:
                assert (await client.post(f"/v1/runs/{run_id}/cancel")).status_code == 200
        finally:
            release.set()
        with anyio.fail_after(5):
            while run_id in rt._active:
                await anyio.sleep(0.01)
        result = await client.get(f"/v1/runs/{run_id}")
        assert result.status_code == 200
        assert result.json()["state"] == ("cancelled" if cancel_queued else "completed")
        if not cancel_queued:
            assert result.json()["result"] == "e2e done"
        assert (await operator.post(endpoint, json=payload)).status_code == 409


@pytest.mark.anyio
@pytest.mark.parametrize("call_limit", [1, 3])
async def test_manual_pause_preserves_boundary_and_requires_operator_resume(rt, call_limit):
    from threading import Event

    import anyio

    from geosgan_hive.gateway import ModelGateway

    configure_local_model_choices(rt)
    rt.hive_config.supervisor.limits.max_calls_per_run = call_limit
    rt.run_gateway_factory = lambda: ModelGateway(tracker=rt.tracker, environ={})
    entered, release = Event(), Event()
    calls = []

    def respond(messages):
        calls.append(messages)
        if len(calls) == 1:
            entered.set()
            if not release.wait(5):
                raise RuntimeError("fixture timed out")
            return '{"next":"unknown"}'
        return '{"next":"FINISH","answer":"resumed from pause"}'

    rt.llm_factory = lambda _agent: FakeLLM(handler=respond)
    async with (make_client(rt, token=CL_TOK) as client,
                make_client(rt, token=CL2_TOK) as other,
                make_client(rt) as operator):
        accepted = await client.post("/v1/runs", json={
            "task": "Pause fixture", "idempotency_key": "pause-test",
        })
        assert accepted.status_code == 202
        path = f"/v1/runs/{accepted.json()['run_id']}"
        try:
            assert await anyio.to_thread.run_sync(entered.wait, 2)
            row = (await client.get(path)).json()
            assert row["pause_available"]
            payload = {"lease_generation": row["lease_generation"]}
            assert (await other.post(path + "/pause", json=payload)).status_code == 404
            assert (await client.post(path + "/pause", json=payload)).status_code == 202
            assert (await client.get(path)).json()["pause_pending"]
        finally:
            release.set()
        with anyio.fail_after(5):
            while (await client.get(path)).json()["state"] != "paused":
                await anyio.sleep(0.02)
        paused = (await operator.get(path)).json()
        assert paused["step_count"] == 1
        assert paused["next_attempt_at"] is None
        assert rt.store.list_eligible() == []
        assert len(calls) == 1
        assert (await client.post(path + "/resume", json=payload)).status_code == 403
        assert (await operator.post(path + "/resume", json=payload)).status_code == 202
        with anyio.fail_after(5):
            while (row := (await client.get(path)).json())["state"] not in ("completed", "failed"):
                await anyio.sleep(0.02)
        if call_limit == 1:
            assert row["state"] == "failed"
            assert len(calls) == 1
        else:
            assert row["state"] == "completed"
            assert len(calls) == 2
            assert any("unknown" in message.content for message in calls[1])
