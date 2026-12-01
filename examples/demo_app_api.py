"""Offline end-to-end demo of the M6 application API (no API keys, no network
beyond loopback).

Starts the real /v1 server (uvicorn, loopback only) in a thread with scripted
FakeLLM agents, then drives it with plain HTTP requests: health, capabilities,
idempotent task submission, run status + events, usage — and a client-token
privilege check. Run from the repo root:

    python examples/demo_app_api.py

Requires the optional extra:  pip install -e ".[api]"
"""

from __future__ import annotations

import json
import os
import socket
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path


def main() -> None:
    from geosgan_hive import HiveConfig
    from geosgan_hive.app import check_api_deps, create_app
    from geosgan_hive.app.config import ApiServerConfig
    from geosgan_hive.app.runtime import ApiRuntime
    from geosgan_hive.checkpoints import CheckpointStore, PersistMode
    from geosgan_hive.llm import FakeLLM

    print("api extra pins:", check_api_deps())

    tmp = Path(tempfile.mkdtemp(prefix="hive-api-demo-"))
    (tmp / "ws").mkdir()
    os.environ["HIVE_API_OPERATOR_TOKEN"] = "demo-operator-token-" + "o" * 32
    os.environ["HIVE_API_CLIENT_TOKEN"] = "demo-client-token-" + "c" * 32

    cfg = HiveConfig.model_validate({
        "supervisor": {"name": "supervisor", "description": "s", "system_prompt": "s",
                       "model": "ollama/llama3.2", "max_steps": 10,
                       "permissions": {"allow_tools": False, "allow_delegation": True,
                                       "allowed_agents": ["researcher"]}},
        "agents": [
            {"name": "researcher", "description": "r", "system_prompt": "r",
             "model": "ollama/llama3.2",
             "permissions": {"allow_tools": True, "allowed_tools": ["calculator"],
                             "allow_delegation": False, "allowed_agents": []},
             "limits": {"max_tool_steps": 5, "max_calls_per_run": 20,
                        "timeout_seconds": 60}},
        ],
        "checkpoint": {"path": str(tmp / "cp.db"), "persist_mode": "metadata_only"},
        "tools": {"enabled": ["calculator"], "workspace_root": str(tmp / "ws"),
                  "allow_write": False, "approval": {"expiry_seconds": 600}},
    })
    store = CheckpointStore(str(tmp / "cp.db"), persist_mode=PersistMode.METADATA_ONLY)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    scfg = ApiServerConfig(port=port)

    class FakeGateway:
        def bind(self, model, *, agent=None, **kw):
            class _C:
                def complete(self, messages, **k):
                    return "ok"
            return _C()

    def llm_factory(agent):
        if agent == "supervisor":
            step = {"n": 0}

            def sup(msgs):
                step["n"] += 1
                if step["n"] == 1:
                    return json.dumps({"next": "researcher"})
                return json.dumps({"next": "FINISH",
                                   "answer": "The API run finished offline."})
            return FakeLLM(handler=sup)
        return FakeLLM(handler=lambda msgs: "researcher: 6*7=42")

    rt = ApiRuntime(hive_config=cfg, store=store, llm_gateway=FakeGateway(),
                    server_config=scfg, llm_factory=llm_factory)

    import uvicorn

    app = create_app(rt)
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port,
                                            log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.05)
    base = f"http://127.0.0.1:{port}"
    op = os.environ["HIVE_API_OPERATOR_TOKEN"]
    cl = os.environ["HIVE_API_CLIENT_TOKEN"]

    def call(path, *, token=None, method="GET", body=None, host=None):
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

    try:
        st, body = call("/v1/health")
        print(f"GET /v1/health -> {st} {body}")
        st, body = call("/v1/ready")
        print(f"GET /v1/ready (no token) -> {st} (401 expected)")
        st, body = call("/v1/capabilities", token=op)
        caps = json.loads(body)
        print(f"GET /v1/capabilities -> {st} agents={[a['name'] for a in caps['agents']]} "
              f"zero_cost={caps['zero_cost_local_providers']} "
              f"mcp_dispatch={caps['mcp']['production_dispatch']}")
        st, _ = call("/v1/ready", token=op, host="evil.example")
        print(f"GET /v1/ready with evil Host -> {st} (421 expected)")
        payload = json.dumps({"task": "compute 6*7 and summarize", "idempotency_key": "demo-1"})
        st, body = call("/v1/runs", token=cl, method="POST", body=payload)
        print(f"POST /v1/runs (client) -> {st} {body}")
        rid = json.loads(body)["run_id"]
        st, body = call("/v1/runs", token=cl, method="POST", body=payload)
        print(f"POST /v1/runs again (same key) -> {st} idempotent="
              f"{json.loads(body)['idempotent']} same_run="
              f"{json.loads(body)['run_id'] == rid}")
        state = "queued"
        for _ in range(100):
            st, body = call(f"/v1/runs/{rid}", token=cl)
            state = json.loads(body)["state"]
            if state in ("completed", "failed", "cancelled"):
                break
            time.sleep(0.1)
        print(f"GET /v1/runs/{rid[:8]}… -> state={state} result="
              f"{json.loads(body)['result']!r}")
        st, body = call(f"/v1/runs/{rid}/events", token=cl)
        print(f"GET /v1/runs/…/events -> {st} types="
              f"{[e['type'] for e in json.loads(body)['events']]}")
        st, body = call("/v1/usage", token=op)
        print(f"GET /v1/usage (operator) -> {st} agents="
              f"{sorted(json.loads(body)['usage_by_agent'])}")
        st, _ = call("/v1/usage", token=cl)
        print(f"GET /v1/usage (client) -> {st} (403 expected)")
        st, _ = call(f"/v1/runs/{rid}", token=op)
        print(f"GET /v1/runs/… (operator cross-access) -> {st}")
    finally:
        server.should_exit = True
        thread.join(15)
        rt.shutdown()
        store.close()
    print("DEMO OK — offline application API end-to-end over loopback")


if __name__ == "__main__":
    main()
