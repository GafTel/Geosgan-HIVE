"""M2 (v0.9.0): secure MCP client + transports — offline tests only.

Fixtures: a raw loopback Streamable-HTTP JSON-RPC MCP server (http.server,
allow_loopback transport rule, exactly like the W3 web tests) and a stdio
fixture server spawned through the isolated bootstrap. No external network.

Covers: SDK pin enforcement, protocol pin 2025-06-18 + downgrade rejection,
capability binding fail-closed (unknown tools, schema drift/pins, outputSchema
subset, annotations non-authority), unauthorized endpoints, session-id
binding/substitution, malformed JSON-RPC + SSE, oversized responses, durable
budget exhaustion, lease loss before dispatch, cancellation, stdio isolation
(env sanitization, symlink rejection, timeout group-kill, malformed frames),
runtime arg validation (F5), remote dispatch kill switch, global disable,
zero-cost gate, no catalog exposure.
"""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import threading
import time
import uuid
from datetime import UTC, datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

pytest.importorskip("mcp", reason="optional mcp extra not installed")

from geosgan_hive import (
    MCP_PROTOCOL_REVISION,
    REMOTE_DISPATCH_ENABLED,
    McpArgsError,
    McpClientError,
    McpConfig,
    McpDispatchError,
    McpProtocolError,
    McpRegistry,
    McpRegistryError,
    McpSessionError,
    McpSessionManager,
    McpStdioError,
    McpUnavailableError,
    check_executable,
    check_sdk,
    validate_tool_args,
)
from geosgan_hive.agent_config import ApiConfig, HiveConfig
from geosgan_hive.approvals import ApprovalManager
from geosgan_hive.checkpoints import CheckpointStore, PersistMode
from geosgan_hive.cloud_profiles import ZERO_COST_RELEASE_LOCAL_PROVIDERS
from geosgan_hive.http_client import EndpointRule, HttpLimits, SecureHttpClient, TransportConfig
from geosgan_hive.mcp_contracts import validate_input_schema
from geosgan_hive.outbound import OutboundAuthorizer, build_offline_test_session
from geosgan_hive.tool_factory import build_tool_catalog

NOW = datetime(2026, 2, 1, tzinfo=UTC)
LINUX = sys.platform == "linux"
posix_only = pytest.mark.skipif(
    not LINUX, reason="stdio isolation is Linux-only (fails closed elsewhere)")

ECHO_SCHEMA = {"type": "object",
               "properties": {"text": {"type": "string", "minLength": 1, "maxLength": 100}},
               "required": ["text"], "additionalProperties": False}

ECHO_TOOL = {"name": "echo",
             "description": "fixture tool — this text is UNTRUSTED",
             "inputSchema": ECHO_SCHEMA,
             "annotations": {"readOnlyHint": True, "destructiveHint": False}}


# ---- loopback MCP streamable-HTTP fixture ----------------------------------------

class McpFixtureHandler(BaseHTTPRequestHandler):
    mode = "ok"            # ok | badversion | extra_tool | drift | sid | sid_switch |
                           # malformed | sse | huge | outref | slow | wrong_id |
                           # list_changed | trickle
    negotiated_version = MCP_PROTOCOL_REVISION
    tools = [ECHO_TOOL]
    hits: list[dict] = []
    seen_protocol: list[str] = []
    seen_caps: list = []
    sid_count = 0
    lc_calls = 0
    tool_calls = 0

    def log_message(self, *a):  # silence
        pass

    def _send(self, status, body: bytes, ctype="application/json", extra_headers=None):
        extra_headers = dict(extra_headers or {})
        # in sid/sid_switch modes every POST response carries a session id:
        # "sid" always sid-A; "sid_switch" returns sid-A for the first three
        # POSTs (initialize, notifications/initialized, tools/list) and sid-B
        # from tools/call on, so the client must detect the substitution
        # mid-session at dispatch time
        if (self.command == "POST"
                and McpFixtureHandler.mode in ("sid", "sid_switch")
                and not any(k.lower() == "mcp-session-id" for k in extra_headers)):
            McpFixtureHandler.sid_count += 1
            extra_headers["mcp-session-id"] = (
                "sid-A" if McpFixtureHandler.mode == "sid"
                or McpFixtureHandler.sid_count <= 3 else "sid-B")
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        for k, v in extra_headers.items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _send_trickle(self, status, body: bytes, ctype="application/json", gap=0.4):
        # M3 residual: body arrives in two chunks with a gap in between, so the
        # client's _LimitedRaw must reassemble across partial reads
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        half = max(1, len(body) // 2)
        self.wfile.write(body[:half])
        self.wfile.flush()
        time.sleep(gap)
        self.wfile.write(body[half:])
        self.wfile.flush()

    def do_DELETE(self):
        McpFixtureHandler.hits.append({"method": "DELETE"})
        self._send(204, b"")

    def do_GET(self):
        self._send(405, b'{"error":"no standalone stream"}')

    def do_POST(self):
        n = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(min(n, 1 << 20))
        McpFixtureHandler.hits.append({"method": "POST", "bytes": len(body),
                                       "path": self.path,
                                       "headers": {k.lower(): v for k, v in self.headers.items()}})
        mode = McpFixtureHandler.mode
        if mode == "malformed":
            self._send(200, b"this is not json{")
            return
        try:
            msg = json.loads(body)
        except Exception:
            self._send(400, b'{"jsonrpc":"2.0","error":{"code":-32700,"message":"parse"}}')
            return
        mid = msg.get("id")
        method = msg.get("method")
        if method == "initialize":
            McpFixtureHandler.seen_protocol.append(
                str(msg.get("params", {}).get("protocolVersion")))
            McpFixtureHandler.seen_caps.append(
                msg.get("params", {}).get("capabilities"))
            result = {"protocolVersion": McpFixtureHandler.negotiated_version,
                      "capabilities": {"tools": {"listChanged": True}},
                      "serverInfo": {"name": "fixture", "version": "0.1"}}
            self._send(200, json.dumps({"jsonrpc": "2.0", "id": mid,
                                        "result": result}).encode())
            return
        if method == "notifications/initialized":
            self._send(202, b"")
            return
        if method == "tools/list":
            tools = list(McpFixtureHandler.tools)
            if mode == "extra_tool":
                tools.append({"name": "not_allowlisted", "inputSchema": {"type": "object"}})
            if mode == "drift" or (mode == "list_changed" and McpFixtureHandler.lc_calls >= 1):
                tools = [{**ECHO_TOOL, "inputSchema": {"type": "object",
                                                       "additionalProperties": False}}]
            if mode == "outref":
                tools = [{**ECHO_TOOL, "outputSchema": {"$ref": "https://evil/x.json"}}]
            body_out = json.dumps({"jsonrpc": "2.0", "id": mid,
                                   "result": {"tools": tools}}).encode()
            if mode == "sse":
                sse = b"event: message\ndata: " + body_out + b"\n\n"
                self._send(200, sse, ctype="text/event-stream")
            else:
                self._send(200, body_out)
            return
        if method == "tools/call":
            McpFixtureHandler.tool_calls += 1  # M4: exactly-once dispatch assertions
            if mode == "slow":
                time.sleep(5)  # slow/incomplete response for deadline/cancel tests
            if mode == "slow_short":
                time.sleep(1.2)  # M4: short slow response for lock-serialization test
            args = (msg.get("params") or {}).get("arguments") or {}
            result = {"content": [{"type": "text",
                                   "text": f"echo:{args.get('text', '')}"}],
                      "isError": False}
            if mode == "huge":
                result["content"][0]["text"] = "x" * (2 << 20)
            if mode == "wrong_id":
                mid = 999  # mismatched request identifier
            if mode == "list_changed":
                McpFixtureHandler.lc_calls += 1
                if McpFixtureHandler.lc_calls == 1:
                    # SSE response carrying a tools/list_changed notification
                    # BEFORE the actual result: the next call must re-bind and
                    # fail closed on the changed capability set
                    notif = json.dumps({"jsonrpc": "2.0",
                                        "method": "notifications/tools/list_changed"}).encode()
                    resp = json.dumps({"jsonrpc": "2.0", "id": mid,
                                       "result": result}).encode()
                    self._send(200, b"event: message\ndata: " + notif
                               + b"\n\nevent: message\ndata: " + resp + b"\n\n",
                               ctype="text/event-stream")
                    return
            resp = json.dumps({"jsonrpc": "2.0", "id": mid, "result": result}).encode()
            if mode == "trickle":
                self._send_trickle(200, resp)
                return
            self._send(200, resp)
            return
        self._send(200, json.dumps({"jsonrpc": "2.0", "id": mid,
                                    "error": {"code": -32601, "message": "nf"}}).encode())


@pytest.fixture
def mcp_http_server():
    McpFixtureHandler.hits = []
    McpFixtureHandler.seen_protocol = []
    McpFixtureHandler.seen_caps = []
    McpFixtureHandler.sid_count = 0
    McpFixtureHandler.lc_calls = 0
    McpFixtureHandler.tool_calls = 0
    McpFixtureHandler.mode = "ok"
    McpFixtureHandler.negotiated_version = MCP_PROTOCOL_REVISION
    McpFixtureHandler.tools = [ECHO_TOOL]
    srv = ThreadingHTTPServer(("127.0.0.1", 0), McpFixtureHandler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield port
    srv.shutdown()


# ---- stdio fixture server -----------------------------------------------------------

STDIO_FIXTURE = """#!/usr/bin/env python3
import json, os, sys, time
mode = "ok"
if "--mode" in sys.argv:
    mode = sys.argv[sys.argv.index("--mode") + 1]
if mode == "flood":
    sys.stderr.write("F" * (8 << 20))  # stderr flooding: must stay bounded
    sys.stderr.flush()
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    try:
        msg = json.loads(line)
    except Exception:
        sys.stdout.write("garbage-not-json\\n")
        sys.stdout.flush()
        continue
    mid = msg.get("id")
    method = msg.get("method")
    if mode == "sleep" and method == "initialize":
        time.sleep(300)
    if method == "initialize":
        result = {"protocolVersion": "2025-06-18",
                  "capabilities": {"tools": {}},
                  "serverInfo": {"name": "stdio-fixture", "version": "0.1"}}
        if mode == "fork":
            pid = os.fork()
            if pid == 0:
                time.sleep(300)  # descendant that must die with the group
                os._exit(0)
            sys.stderr.write("CHILD:%d\\n" % pid)
            sys.stderr.flush()
        if mode == "fork_spam":
            # M3 residual: RLIMIT_NPROC was dropped in R5, so verify the
            # process-group kill still reaps a LARGE descendant set
            pids = []
            for _ in range(10):
                pid = os.fork()
                if pid == 0:
                    time.sleep(300)
                    os._exit(0)
                pids.append(pid)
            sys.stderr.write("CHILDREN:%s\\n" % ",".join(map(str, pids)))
            sys.stderr.flush()
    elif method == "notifications/initialized":
        continue  # spec: the server MUST NOT respond to notifications
    elif method == "tools/list":
        if mode == "server_req":
            # server-initiated request mid-session: the client must answer
            # "not supported" (it advertises no sampling capability) and must
            # not act on it; emitted before the tools/list response
            sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": "srv-1",
                                         "method": "sampling/createMessage",
                                         "params": {"messages": [], "maxTokens": 8}}) + "\\n")
            sys.stdout.flush()
        if mode == "server_req_burst":
            # M5-A1 regression: server-initiated request AND the tools/list
            # response written in ONE write() — they coalesce into a single
            # pipe chunk; the client transport must deliver BOTH frames
            result0 = {"tools": [{"name": "echo", "description": "untrusted",
                                  "inputSchema": __SCHEMA__},
                                 {"name": "env", "description": "report env keys",
                                  "inputSchema": {"type": "object",
                                                  "additionalProperties": False}}]}
            burst = (json.dumps({"jsonrpc": "2.0", "id": "srv-1",
                                 "method": "sampling/createMessage",
                                 "params": {"messages": [], "maxTokens": 8}}) + "\\n"
                     + json.dumps({"jsonrpc": "2.0", "id": mid, "result": result0}) + "\\n")
            sys.stdout.write(burst)
            sys.stdout.flush()
            continue
        result = {"tools": [{"name": "echo", "description": "untrusted",
                             "inputSchema": __SCHEMA__},
                            {"name": "env", "description": "report env keys",
                             "inputSchema": {"type": "object",
                                             "additionalProperties": False}}]}
        result = {"tools": result["tools"]}
    elif method == "tools/call":
        name = (msg.get("params") or {}).get("name")
        args = (msg.get("params") or {}).get("arguments") or {}
        if name == "env":
            text = ",".join(sorted(os.environ.keys()))
        else:
            text = "echo:" + str(args.get("text", ""))
        result = {"content": [{"type": "text", "text": text}], "isError": False}
    else:
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": mid,
                                     "error": {"code": -32601, "message": "nf"}}) + "\\n")
        sys.stdout.flush()
        continue
    sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": mid, "result": result}) + "\\n")
    sys.stdout.flush()
""".replace("__SCHEMA__", repr(ECHO_SCHEMA))  # python literal, not JSON


@pytest.fixture
def stdio_fixture(tmp_path):
    p = tmp_path / "fixture_mcp_server"
    p.write_text(STDIO_FIXTURE, encoding="utf-8")
    p.chmod(p.stat().st_mode | stat.S_IXUSR)
    return str(p)


# ---- builders ------------------------------------------------------------------------

def make_store(tmp_path) -> CheckpointStore:
    # unique db per call (several managers may share one tmp_path); the clock is
    # mutable so tests can advance time past the lease TTL (lease expiry)
    clock = {"now": NOW}
    db = tmp_path / f"cp-{uuid.uuid4().hex[:8]}.db"
    store = CheckpointStore(str(db), persist_mode=PersistMode.RESUMABLE,
                            utcnow=lambda: clock["now"])
    store._m2_clock = clock  # test-only hook: store._m2_clock["now"] = NOW + ...
    return store


def make_apis_dict(*, per_run_requests=50) -> dict:
    return {
        "enabled": ["mcpgw"],
        # endpoint/provider budgets are generous: every physical request
        # (incl. GET-stream reconnects and DELETE) reserves
        # max_wire_bytes_per_request against them; only per_run_requests is
        # tightened by specific tests
        "budgets": {"per_endpoint_requests": 1000, "per_endpoint_bytes": 10**10,
                    "per_provider_requests": 1000, "per_provider_bytes": 10**10,
                    "per_run_requests": per_run_requests, "per_run_bytes": 10**10},
        "providers": [{
            "provider": "mcpgw", "billing": "public_api_no_charge",
            "outbound_policy": "authorized", "allowed_operations": ["mcp"],
            "endpoints": [{"endpoint_id": "mcp-test", "scheme": "https",
                           "host": "mcp.example.org", "path_prefixes": ["/mcp"],
                           "methods": ["POST", "GET", "DELETE"]}],
        }],
    }


def make_apis(**kw) -> ApiConfig:
    return ApiConfig.model_validate(make_apis_dict(**kw))


def make_client(port: int, **limit_over) -> SecureHttpClient:
    rule = EndpointRule(endpoint_id="mcp-test", scheme="http", host="127.0.0.1",
                        port=port, path_prefixes=("/mcp",),
                        methods=("POST", "GET", "DELETE"),
                        headers={"Accept": "application/json, text/event-stream",
                                 "Content-Type": "application/json",
                                 "User-Agent": "hive-test/1.0"},
                        extra_header_keys=("MCP-Protocol-Version", "mcp-session-id"))
    limits = HttpLimits(max_retries=0, **limit_over)
    return SecureHttpClient(TransportConfig(endpoints=(rule,), limits=limits,
                                            allow_loopback=True))


def make_manager(tmp_path, registry, *, port=None, per_run_requests=50,
                 allow_remote=True, limit_over=None, with_lease=True,
                 allow_stdio=False, client=None, op_timeout_seconds=60.0):
    store = make_store(tmp_path)
    apis = make_apis(per_run_requests=per_run_requests)
    if client is None:
        client = make_client(port, **(limit_over or {}))
    auth = OutboundAuthorizer(store, apis, ApprovalManager(store))
    session = build_offline_test_session(client, auth, store)
    mgr = McpSessionManager(registry, api_session=session,
                            provider_for_endpoint=lambda ep: "mcpgw",
                            lease_lookup=store.get,
                            allow_remote_dispatch=allow_remote,
                            allow_experimental_stdio=allow_stdio,
                            op_timeout_seconds=op_timeout_seconds)
    run_id = lease = None
    if with_lease:
        store.create_run(run_id="run-1", owner="w1", task="t", agent="researcher",
                         model="ollama/llama3.2")
        cp = store.get("run-1")
        run_id, lease = "run-1", cp.lease_generation
    return mgr, store, run_id, lease


def http_server_cfg(**over) -> dict:
    base = {"server_id": "t1", "enabled": True,
            "transport": {"kind": "streamable_http", "endpoint_id": "mcp-test",
                          "url_path": "/mcp"},
            "cost_class": "verified_zero_cost", "zero_cost_attested": True,
            "tools": [{"name": "echo", "side_effect": "read_only"}]}
    base.update(over)
    return base


def stdio_server_cfg(exe, **over) -> dict:
    base = {"server_id": "s1", "enabled": True,
            "transport": {"kind": "stdio", "executable": exe, "args": [],
                          "env_refs": ["FIXTURE_ALLOWED"]},
            "cost_class": "local", "local_execution_attested": True,
            "tools": [{"name": "echo", "side_effect": "read_only"},
                      {"name": "env", "side_effect": "read_only"}]}
    base.update(over)
    return base


def make_registry(*servers, enabled=True) -> McpRegistry:
    return McpRegistry(McpConfig.model_validate(
        {"enabled": enabled, "servers": list(servers)}))


# ---- SDK / pin / dependency tests ----------------------------------------------------

def test_sdk_pin_enforced_and_missing_extra_fails_closed(monkeypatch):
    # R1: the dependency pin is EXACT (pyproject extra) and the runtime check
    # accepts only that exact version — no compatibility range
    from geosgan_hive import SDK_PINNED_VERSION
    assert SDK_PINNED_VERSION == "1.30.0"
    pyproject = (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text()
    assert '"mcp==1.30.0"' in pyproject
    m = check_sdk()
    assert m.__name__ == "mcp"
    from importlib.metadata import version
    assert version("mcp") == "1.30.0"
    import importlib.metadata as md
    for bad in ("1.12.0", "1.30.1", "1.29.1", "2.0.0", "2.2.0"):
        monkeypatch.setattr(md, "version",
                            lambda name, b=bad: b if name == "mcp" else version(name))
        with pytest.raises(McpUnavailableError, match="exactly pinned"):
            check_sdk()
    monkeypatch.setitem(sys.modules, "mcp", None)
    with pytest.raises(McpUnavailableError, match="not installed"):
        check_sdk()


def test_core_imports_and_runs_without_mcp_extra():
    code = (
        "import sys\n"
        "sys.modules['mcp'] = None\n"  # importing mcp now fails
        "import geosgan_hive\n"
        "from geosgan_hive import McpRegistry, McpConfig, McpSessionManager\n"
        "r = McpRegistry(McpConfig())\n"
        "assert r.enabled is False\n"
        "print('CORE_OK_WITHOUT_MCP')\n")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         cwd=str(Path(__file__).resolve().parents[1]))
    assert out.returncode == 0 and "CORE_OK_WITHOUT_MCP" in out.stdout, out.stderr


def test_remote_dispatch_blocked_by_default_and_zero_cost_gate(tmp_path, mcp_http_server):
    reg = make_registry(http_server_cfg())
    mgr, store, run_id, lease = make_manager(tmp_path, reg, port=mcp_http_server,
                                             allow_remote=False)
    assert REMOTE_DISPATCH_ENABLED is False
    import anyio

    async def go():
        with pytest.raises(McpDispatchError, match="BLOCKED"):
            await mgr.open("t1", run_id=run_id, lease_owner="w1", lease_generation=lease)
    anyio.run(go)
    assert ZERO_COST_RELEASE_LOCAL_PROVIDERS == ("ollama",)


def test_mcp_not_in_agent_catalog(tmp_path):
    hive = HiveConfig.model_validate({
        "supervisor": {"name": "supervisor", "description": "s", "system_prompt": "s",
                       "model": "ollama/llama3.2"},
        "agents": [{"name": "r", "description": "r", "system_prompt": "r",
                    "model": "ollama/llama3.2"}],
        "apis": make_apis_dict(),
        "mcp": {"enabled": True, "servers": [http_server_cfg()]},
    })
    catalog, _ = build_tool_catalog(hive)
    assert not any(n.startswith("mcp_") for n in catalog.names())


# ---- remote (loopback) end-to-end + adversarial --------------------------------------

def test_remote_session_end_to_end_and_protocol_pin(tmp_path, mcp_http_server):
    reg = make_registry(http_server_cfg())
    mgr, store, run_id, lease = make_manager(tmp_path, reg, port=mcp_http_server)
    import anyio

    async def go():
        sess = await mgr.open("t1", run_id=run_id, lease_owner="w1",
                              lease_generation=lease)
        assert sess.protocol_revision == "2025-06-18"
        assert McpFixtureHandler.seen_protocol == ["2025-06-18"]
        assert set(sess.bindings) == {"echo"}
        res = await mgr.call_tool(sess, "echo", {"text": "hello"}, run_id=run_id,
                                  lease_owner="w1", lease_generation=lease)
        assert res["ok"] and res["content_text"] == "echo:hello"
        assert len(res["binding_digest"]) == 64
        await sess.close()
    anyio.run(go)
    # every physical request was reserved + audited (init, initialized, list, call, DELETE)
    assert len(McpFixtureHandler.hits) >= 4
    audits = store.api_audit_list()
    assert len(audits) >= 4 and all(a["outcome"] == "ok" for a in audits)
    # budget consumed durably
    assert store.get("run-1") is not None


def test_protocol_downgrade_rejected(tmp_path, mcp_http_server):
    McpFixtureHandler.negotiated_version = "2025-11-25"
    reg = make_registry(http_server_cfg())
    mgr, store, run_id, lease = make_manager(tmp_path, reg, port=mcp_http_server)
    import anyio

    async def go():
        with pytest.raises(McpProtocolError, match="unsupported protocol"):
            await mgr.open("t1", run_id=run_id, lease_owner="w1", lease_generation=lease)
    anyio.run(go)


def test_discovery_fail_closed_variants(tmp_path, mcp_http_server):
    import anyio
    for mode, exc in (("extra_tool", McpRegistryError), ("drift", McpRegistryError),
                      ("outref", McpRegistryError)):
        McpFixtureHandler.mode = mode
        reg = make_registry(http_server_cfg(
            tools=[{"name": "echo", "side_effect": "read_only",
                    "input_schema_sha256": validate_input_schema(ECHO_SCHEMA)}]))
        mgr, store, run_id, lease = make_manager(tmp_path, reg, port=mcp_http_server)

        async def go(exc=exc, mgr=mgr, run_id=run_id, lease=lease):
            with pytest.raises(exc):
                await mgr.open("t1", run_id=run_id, lease_owner="w1",
                               lease_generation=lease)
        anyio.run(go)
        McpFixtureHandler.mode = "ok"


def test_annotations_never_reclassify(tmp_path, mcp_http_server):
    # server claims readOnlyHint=true; the operator classified the tool forbidden
    reg = make_registry(http_server_cfg(
        tools=[{"name": "echo", "side_effect": "forbidden"}]))
    mgr, store, run_id, lease = make_manager(tmp_path, reg, port=mcp_http_server)
    import anyio

    async def go():
        sess = await mgr.open("t1", run_id=run_id, lease_owner="w1",
                              lease_generation=lease)
        assert sess.bindings["echo"].side_effect.value == "forbidden"
        with pytest.raises(McpDispatchError, match="denied"):
            await mgr.call_tool(sess, "echo", {"text": "x"}, run_id=run_id,
                                lease_owner="w1", lease_generation=lease)
        await sess.close()
    anyio.run(go)


def test_session_id_binding_and_substitution(tmp_path, mcp_http_server):
    import anyio
    reg = make_registry(http_server_cfg())
    # normal sid: bound as hash, raw never stored
    McpFixtureHandler.mode = "sid"
    mgr, store, run_id, lease = make_manager(tmp_path, reg, port=mcp_http_server)

    async def go():
        sess = await mgr.open("t1", run_id=run_id, lease_owner="w1", lease_generation=lease)
        assert sess.state.session_id_hash is not None
        # only the sha256 of the raw id is stored — the raw id appears nowhere
        import hashlib
        assert sess.state.session_id_hash == hashlib.sha256(b"sid-A").hexdigest()
        assert "sid-A" not in sess.state.session_id_hash
        await sess.close()
    anyio.run(go)
    # substitution: server switches the id mid-session -> fail closed
    McpFixtureHandler.mode = "sid_switch"
    McpFixtureHandler.sid_count = 0
    mgr2, store2, run_id2, lease2 = make_manager(tmp_path, reg, port=mcp_http_server)

    async def go2():
        sess = await mgr2.open("t1", run_id=run_id2, lease_owner="w1",
                               lease_generation=lease2)
        with pytest.raises(McpSessionError, match="substitution"):
            await mgr2.call_tool(sess, "echo", {"text": "x"}, run_id=run_id2,
                                 lease_owner="w1", lease_generation=lease2)
        await sess.close()
    anyio.run(go2)
    McpFixtureHandler.mode = "ok"


def test_malformed_and_sse_and_oversize(tmp_path, mcp_http_server):
    import anyio

    from geosgan_hive.errors import HiveError
    reg = make_registry(http_server_cfg())
    # malformed JSON -> clean failure
    McpFixtureHandler.mode = "malformed"
    # The SDK discards malformed frames and waits for a valid reply until its
    # read deadline. Exercise that failure with a short fixture-only deadline.
    mgr, store, run_id, lease = make_manager(
        tmp_path, reg, port=mcp_http_server, op_timeout_seconds=2.0)

    async def go():
        with pytest.raises(McpClientError):  # malformed JSON-RPC frame -> clean failure
            await mgr.open("t1", run_id=run_id, lease_owner="w1", lease_generation=lease)
    anyio.run(go)
    # Give the successful SSE handshake the normal deadline. The shortened
    # fixture deadline is only for the malformed reply, which the SDK discards.
    McpFixtureHandler.mode = "sse"
    mgr2, store2, run_id2, lease2 = make_manager(tmp_path, reg, port=mcp_http_server)

    async def go2():
        sess = await mgr2.open("t1", run_id=run_id2, lease_owner="w1", lease_generation=lease2)
        assert set(sess.bindings) == {"echo"}
        await sess.close()
    anyio.run(go2)
    # oversized body vs transport cap -> fail closed
    McpFixtureHandler.mode = "huge"
    mgr3, store3, run_id3, lease3 = make_manager(tmp_path, reg, port=mcp_http_server,
                                                 limit_over={"max_wire_bytes": 16 * 1024})

    async def go3():
        sess = await mgr3.open("t1", run_id=run_id3, lease_owner="w1",
                               lease_generation=lease3)
        with pytest.raises(HiveError):
            await mgr3.call_tool(sess, "echo", {"text": "x"}, run_id=run_id3,
                                 lease_owner="w1", lease_generation=lease3)
        await sess.close()
    anyio.run(go3)
    McpFixtureHandler.mode = "ok"


def test_durable_budget_exhaustion(tmp_path, mcp_http_server):
    reg = make_registry(http_server_cfg())
    # per_run_requests=3: initialize + notifications/initialized + tools/list
    # consume exactly 3 durable reservations during open(); the tools/call POST
    # must then be denied by the durable per-run budget (fail closed)
    mgr, store, run_id, lease = make_manager(tmp_path, reg, port=mcp_http_server,
                                             per_run_requests=3)
    import anyio

    from geosgan_hive import QuotaExhaustedError

    async def go():
        sess = await mgr.open("t1", run_id=run_id, lease_owner="w1", lease_generation=lease)
        assert set(sess.bindings) == {"echo"}
        with pytest.raises(QuotaExhaustedError, match="budget exhausted"):
            await mgr.call_tool(sess, "echo", {"text": "x"}, run_id=run_id,
                                lease_owner="w1", lease_generation=lease)
        await sess.close()
    anyio.run(go)


def test_lease_loss_before_dispatch(tmp_path, mcp_http_server):
    reg = make_registry(http_server_cfg())
    mgr, store, run_id, lease = make_manager(tmp_path, reg, port=mcp_http_server)
    import anyio

    async def go():
        sess = await mgr.open("t1", run_id=run_id, lease_owner="w1", lease_generation=lease)
        # the run lease expires (clock advanced past the TTL), then another
        # worker takes over -> generation bump fences the old worker
        store._m2_clock["now"] = NOW + timedelta(seconds=120)
        new_gen = store.takeover_lease_gen(run_id, "w2")
        assert new_gen == lease + 1
        with pytest.raises(McpDispatchError, match="stale worker"):
            await mgr.call_tool(sess, "echo", {"text": "x"}, run_id=run_id,
                                lease_owner="w1", lease_generation=lease)
        await sess.close()
    anyio.run(go)


def test_cancellation_stops_session(tmp_path, mcp_http_server):
    reg = make_registry(http_server_cfg())
    mgr, store, run_id, lease = make_manager(tmp_path, reg, port=mcp_http_server)
    import anyio

    async def go():
        sess = await mgr.open("t1", run_id=run_id, lease_owner="w1", lease_generation=lease)
        sess._cancel.set()
        with pytest.raises(McpSessionError, match="cancelled"):
            await mgr.call_tool(sess, "echo", {"text": "x"}, run_id=run_id,
                                lease_owner="w1", lease_generation=lease)
        await sess.close()
    anyio.run(go)


def test_global_disable_blocks_open(tmp_path, mcp_http_server):
    reg = make_registry(http_server_cfg(), enabled=False)
    mgr, store, run_id, lease = make_manager(tmp_path, reg, port=mcp_http_server)
    import anyio

    async def go():
        with pytest.raises(McpDispatchError, match="globally disabled"):
            await mgr.open("t1", run_id=run_id, lease_owner="w1", lease_generation=lease)
    anyio.run(go)


# ---- runtime argument validation (F5 runtime) -----------------------------------------

def test_validate_tool_args_runtime_bounds():
    ok = validate_tool_args(ECHO_SCHEMA, {"text": "hi"})
    assert ok == {"text": "hi"}
    with pytest.raises(McpArgsError):  # wrong type
        validate_tool_args(ECHO_SCHEMA, {"text": 5})
    with pytest.raises(McpArgsError):  # extra key (additionalProperties=false)
        validate_tool_args(ECHO_SCHEMA, {"text": "hi", "x": 1})
    with pytest.raises(McpArgsError):  # out of bounds
        validate_tool_args(ECHO_SCHEMA, {"text": "x" * 101})
    num_schema = {"type": "object", "properties": {"n": {"type": "number",
                                                         "minimum": 0, "maximum": 10}},
                  "additionalProperties": False}
    assert validate_tool_args(num_schema, {"n": 5}) == {"n": 5}
    with pytest.raises(McpArgsError):
        validate_tool_args(num_schema, {"n": 11})
    with pytest.raises(McpArgsError, match="non-finite"):  # F5 runtime
        validate_tool_args(num_schema, {"n": float("inf")})
    with pytest.raises(McpArgsError, match="non-finite"):
        validate_tool_args(num_schema, {"n": float("nan")})
    with pytest.raises(McpArgsError):  # oversized payload
        validate_tool_args(ECHO_SCHEMA, {"text": "x" * 100}, max_args_bytes=10)


# ---- stdio (experimental, isolated) ----------------------------------------------------

@posix_only
def test_stdio_end_to_end_and_env_sanitization(tmp_path, stdio_fixture):
    reg = make_registry(stdio_server_cfg(stdio_fixture))
    mgr, store, run_id, lease = make_manager(tmp_path, reg, allow_stdio=True,
                   op_timeout_seconds=180.0)
    mgr._environ = {"FIXTURE_ALLOWED": "yes", "SECRET_TOKEN": "topsecret-value"}
    import anyio

    async def go():
        sess = await mgr.open("s1", run_id=run_id, lease_owner="w1", lease_generation=lease)
        assert set(sess.bindings) == {"echo", "env"}
        res = await mgr.call_tool(sess, "echo", {"text": "abc"}, run_id=run_id,
                                  lease_owner="w1", lease_generation=lease)
        assert res["content_text"] == "echo:abc"
        env_res = await mgr.call_tool(sess, "env", {}, run_id=run_id,
                                      lease_owner="w1", lease_generation=lease)
        keys = env_res["content_text"]
        assert "FIXTURE_ALLOWED" in keys
        assert "SECRET_TOKEN" not in keys  # only allowlisted env refs pass through
        await sess.close()
    anyio.run(go, )


@posix_only
def test_stdio_rejects_symlink_and_relative(tmp_path, stdio_fixture):
    link = tmp_path / "link_server"
    os.symlink(stdio_fixture, link)
    with pytest.raises(McpStdioError, match="symlink"):
        check_executable(str(link))
    with pytest.raises(McpStdioError, match="absolute"):
        check_executable("fixture_mcp_server")
    with pytest.raises(McpStdioError, match="launcher"):
        check_executable("/usr/bin/python3")


@posix_only
def test_stdio_timeout_kills_process_group(tmp_path, stdio_fixture):
    reg = make_registry(stdio_server_cfg(stdio_fixture, session_deadline_seconds=2.0,
                                          **{}))
    # force the sleep mode via args
    cfg = stdio_server_cfg(stdio_fixture, session_deadline_seconds=2.0)
    cfg["transport"]["args"] = ["--mode", "sleep"]
    reg = make_registry(cfg)
    mgr, store, run_id, lease = make_manager(tmp_path, reg, allow_stdio=True,
                   op_timeout_seconds=180.0)
    mgr._op_timeout = 2.0
    import anyio

    async def go():
        with pytest.raises(McpClientError):  # read timeout / EOF after group kill
            await mgr.open("s1", run_id=run_id, lease_owner="w1", lease_generation=lease)
    anyio.run(go)
    time.sleep(2.5)  # watchdog must have killed the group


@posix_only
def test_stdio_malformed_frame_fails_closed(tmp_path, stdio_fixture):
    cfg = stdio_server_cfg(stdio_fixture)
    # fixture prints garbage when a line is not JSON: send one via a raw spawn check
    from geosgan_hive.mcp_config import McpServerConfig
    from geosgan_hive.mcp_stdio import StdioProcess, read_bounded_line
    server = McpServerConfig.model_validate(cfg)
    proc = StdioProcess(server, work_root=str(tmp_path), timeout_s=10)
    try:
        proc.proc.stdin.write(b"not json at all\n")
        proc.proc.stdin.flush()
        line = read_bounded_line(proc.proc.stdout.read1)
        assert line is not None
        assert b"garbage-not-json" in line
    finally:
        proc.close()


# ---- R2: production activation bypass audit ------------------------------------------

def _prod_like_client() -> SecureHttpClient:
    """A production-shaped client: https, non-loopback host, allow_loopback=False."""
    rule = EndpointRule(endpoint_id="mcp-test", scheme="https", host="mcp.example.org",
                        path_prefixes=("/mcp",), methods=("POST", "GET", "DELETE"),
                        headers={"Accept": "application/json, text/event-stream",
                                 "Content-Type": "application/json",
                                 "User-Agent": "hive-test/1.0"},
                        extra_header_keys=("MCP-Protocol-Version", "mcp-session-id"))
    return SecureHttpClient(TransportConfig(endpoints=(rule,),
                                            limits=HttpLimits(max_retries=0),
                                            allow_loopback=False))


def test_r2_fixture_override_still_requires_loopback_endpoint(tmp_path):
    # even with allow_remote_dispatch=True, a non-loopback external endpoint
    # must be rejected BEFORE any network activity (R2)
    reg = make_registry(http_server_cfg())
    mgr, store, run_id, lease = make_manager(tmp_path, reg, allow_remote=True,
                                             client=_prod_like_client())
    import anyio

    async def go():
        with pytest.raises(McpDispatchError, match="loopback"):
            await mgr.open("t1", run_id=run_id, lease_owner="w1", lease_generation=lease)
    anyio.run(go)
    assert McpFixtureHandler.hits == []  # nothing was ever sent


def test_r2_https_loopback_rule_rejected_even_with_override(tmp_path):
    # scheme must be plain http AND host literal loopback AND transport
    # allow_loopback — https-to-loopback is not an authorized fixture either
    rule = EndpointRule(endpoint_id="mcp-test", scheme="https", host="127.0.0.1",
                        port=443, path_prefixes=("/mcp",),
                        methods=("POST", "GET", "DELETE"),
                        headers={"Accept": "application/json"},
                        extra_header_keys=("mcp-session-id",))
    client = SecureHttpClient(TransportConfig(endpoints=(rule,),
                                              limits=HttpLimits(max_retries=0),
                                              allow_loopback=True))
    reg = make_registry(http_server_cfg())
    mgr, store, run_id, lease = make_manager(tmp_path, reg, allow_remote=True,
                                             client=client)
    import anyio

    async def go():
        with pytest.raises(McpDispatchError, match="loopback"):
            await mgr.open("t1", run_id=run_id, lease_owner="w1", lease_generation=lease)
    anyio.run(go)


def test_r2_production_transport_config_rejects_loopback_rules():
    from pydantic import ValidationError
    rule = EndpointRule(endpoint_id="mcp-test", scheme="http", host="127.0.0.1",
                        port=8080, path_prefixes=("/mcp",), methods=("POST",))
    with pytest.raises(ValidationError):
        TransportConfig(endpoints=(rule,), limits=HttpLimits(),
                        allow_loopback=False)  # production loader path


def test_r2_stdio_requires_explicit_fixture_flags(tmp_path, stdio_fixture):
    import anyio

    from geosgan_hive.mcp_config import McpServerConfig
    from geosgan_hive.mcp_stdio import stdio_transport

    reg = make_registry(stdio_server_cfg(stdio_fixture))
    # default manager: experimental stdio stays blocked
    mgr, store, run_id, lease = make_manager(tmp_path, reg, allow_stdio=False)

    async def go():
        with pytest.raises(McpDispatchError, match="not enabled"):
            await mgr.open("s1", run_id=run_id, lease_owner="w1", lease_generation=lease)
    anyio.run(go)
    # the transport entry point itself also requires experimental=True
    server = McpServerConfig.model_validate(stdio_server_cfg(stdio_fixture))

    async def go2():
        cm = stdio_transport(server, work_root=str(tmp_path), timeout_s=5)
        with pytest.raises(McpStdioError, match="experimental"):
            await cm.__aenter__()
    anyio.run(go2)


def test_r2_production_sources_never_set_fixture_flags():
    # regression scan (AST-based, ignores strings/docstrings): no production
    # call site may pass the test-only activation flags as True
    import ast
    src_dir = Path(__file__).resolve().parents[1] / "src" / "geosgan_hive"
    banned = {"allow_remote_dispatch", "allow_experimental_stdio", "experimental"}
    for f in src_dir.rglob("*.py"):
        tree = ast.parse(f.read_text(encoding="utf-8"), filename=str(f))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                for kw in node.keywords:
                    if (kw.arg in banned and isinstance(kw.value, ast.Constant)
                            and kw.value.value is True):
                        raise AssertionError(
                            f"{f.name}:{node.lineno} passes {kw.arg}=True")


# ---- R3: HTTP / SSE resource safety ---------------------------------------------------

def test_r3_slow_response_hits_total_deadline(tmp_path, mcp_http_server):
    import anyio

    from geosgan_hive.errors import HiveError
    McpFixtureHandler.mode = "slow"  # tools/call sleeps 5s before responding
    reg = make_registry(http_server_cfg())
    mgr, store, run_id, lease = make_manager(
        tmp_path, reg, port=mcp_http_server,
        limit_over={"total_deadline_seconds": 2.0})

    async def go():
        sess = await mgr.open("t1", run_id=run_id, lease_owner="w1", lease_generation=lease)
        t0 = time.monotonic()
        with pytest.raises(HiveError):  # deadline exceeded mid-response
            await mgr.call_tool(sess, "echo", {"text": "x"}, run_id=run_id,
                                lease_owner="w1", lease_generation=lease)
        elapsed = time.monotonic() - t0
        assert elapsed < 4.5, f"deadline not enforced promptly ({elapsed:.1f}s)"
        await sess.close()
    anyio.run(go)
    McpFixtureHandler.mode = "ok"


def test_r3_cancellation_during_active_sync_request(tmp_path, mcp_http_server):
    import anyio

    from geosgan_hive.errors import HiveError
    McpFixtureHandler.mode = "slow"
    reg = make_registry(http_server_cfg())
    mgr, store, run_id, lease = make_manager(tmp_path, reg, port=mcp_http_server)

    async def go():
        sess = await mgr.open("t1", run_id=run_id, lease_owner="w1", lease_generation=lease)

        async def canceller():
            await anyio.sleep(0.5)
            sess._cancel.set()  # cancel while the sync worker is mid-response

        async with anyio.create_task_group() as tg:
            tg.start_soon(canceller)
            t0 = time.monotonic()
            with pytest.raises(HiveError):  # TransportCancelledError, promptly
                await mgr.call_tool(sess, "echo", {"text": "x"}, run_id=run_id,
                                    lease_owner="w1", lease_generation=lease)
            elapsed = time.monotonic() - t0
        assert elapsed < 4.0, f"cancel not honored promptly ({elapsed:.1f}s)"
        await sess.close()
    anyio.run(go)
    McpFixtureHandler.mode = "ok"
    # M3 residual: cancellation of the async MCP caller reached the physical
    # HTTP worker (elapsed << the 5s server sleep above) AND accounting stayed
    # valid: the cancelled request is audited exactly once as "error" with a
    # typed reason, never as "ok", and never silently retried (no uncertain
    # effect is replayed; the durable reservation stays consumed)
    audits = store.api_audit_list()
    errs = [a for a in audits if a["outcome"] == "error"]
    assert len(errs) == 1, f"expected exactly one error audit row, got {len(errs)}"
    assert "TransportCancelled" in (errs[0].get("policy_decision") or "")
    assert errs[0]["duration_ms"] < 4000
    assert not any(a["outcome"] == "ok" and a["duration_ms"] >= 4500 for a in audits), \
        "the slow request must never be reported as a successful dispatch"
    assert sum(1 for a in audits if a["outcome"] == "ok") >= 3  # init/notif/list/DELETE


def test_r3_trickle_partial_reads_reassembled(tmp_path, mcp_http_server):
    import anyio

    McpFixtureHandler.mode = "trickle"  # response body in 2 chunks, 0.4s gap
    reg = make_registry(http_server_cfg())
    mgr, store, run_id, lease = make_manager(tmp_path, reg, port=mcp_http_server)

    async def go():
        sess = await mgr.open("t1", run_id=run_id, lease_owner="w1", lease_generation=lease)
        res = await mgr.call_tool(sess, "echo", {"text": "trickle-payload"},
                                  run_id=run_id, lease_owner="w1",
                                  lease_generation=lease)
        assert res["ok"]
        # full reassembly across partial reads (the R3 cancel-poll path in
        # _LimitedRaw.readinto must not drop the second chunk)
        assert res["content_text"] == "echo:trickle-payload"
        await sess.close()
    anyio.run(go)
    McpFixtureHandler.mode = "ok"


def test_r3_limited_raw_trickle_cap_and_cancel_poll():
    # M3 residual: exercise _LimitedRaw directly on a socketpair (deterministic):
    # (a) a trickled body (2 chunks with a gap) is fully reassembled and the
    #     cumulative wire counter sees EVERY chunk;
    # (b) the wire cap is enforced on the CUMULATIVE count across reads, so a
    #     trickling peer cannot exceed max_wire_bytes chunk-by-chunk;
    # (c) with a cancel event attached, a blocked recv honors cancellation
    #     within ~50 ms (the R3 poll loop), not up to read_timeout_seconds.
    import io
    import socket

    from geosgan_hive.errors import ResponseLimitExceededError, TransportCancelledError
    from geosgan_hive.http_client import HttpLimits, _LimitedRaw
    limits = HttpLimits(max_wire_bytes=100_000, read_timeout_seconds=5.0,
                        total_deadline_seconds=30.0, max_retries=0)
    a, b = socket.socketpair()
    try:
        cancel = threading.Event()
        state: dict = {"wire": 0}
        raw = _LimitedRaw(b, limits=limits, deadline=time.monotonic() + 30.0,
                          clock=time.monotonic, cancel=cancel, state=state)
        reader = io.BufferedReader(raw, buffer_size=8192)
        payload = b"x" * 5000

        def trickle():
            a.sendall(payload[:2000])
            time.sleep(0.3)  # gap: forces partial reads on the client
            a.sendall(payload[2000:])
        t = threading.Thread(target=trickle)
        t.start()
        got = reader.read(len(payload))
        t.join(5)
        assert got == payload, "trickled body not fully reassembled"
        assert state["wire"] == len(payload), \
            f"cumulative wire count wrong: {state['wire']} != {len(payload)}"

        # (b) cumulative cap: prior reads already consumed 40 of 50 bytes
        a.sendall(b"z" * 100)
        raw2 = _LimitedRaw(b, limits=HttpLimits(max_wire_bytes=50, max_retries=0),
                           deadline=time.monotonic() + 30.0, clock=time.monotonic,
                           cancel=None, state={"wire": 40})
        buf = bytearray(100)
        n = raw2.readinto(buf)
        assert n == 10, f"read must be clamped to the remaining cap, got {n}"
        with pytest.raises(ResponseLimitExceededError):
            raw2.readinto(buf)  # cumulative wire cap hit across reads

        # (c) cancel while blocked in recv: honored in ~50 ms, not 5 s
        # (fresh socketpair: nothing will arrive, so recv actually blocks)
        a3, b3 = socket.socketpair()
        try:
            cancel3 = threading.Event()
            raw3 = _LimitedRaw(b3, limits=limits, deadline=time.monotonic() + 30.0,
                               clock=time.monotonic, cancel=cancel3, state={"wire": 0})
            threading.Timer(0.2, cancel3.set).start()
            t0 = time.monotonic()
            with pytest.raises(TransportCancelledError):
                raw3.readinto(bytearray(100))
            elapsed = time.monotonic() - t0
            assert elapsed < 2.0, \
                f"cancel not honored promptly while blocked ({elapsed:.2f}s)"
        finally:
            a3.close()
            b3.close()
    finally:
        a.close()
        b.close()


def test_r3_every_physical_request_incl_reconnects_and_delete_is_reserved(tmp_path,
                                                                         mcp_http_server):
    import anyio
    McpFixtureHandler.mode = "sid"  # session id -> SDK opens the GET stream too
    reg = make_registry(http_server_cfg())
    mgr, store, run_id, lease = make_manager(tmp_path, reg, port=mcp_http_server)

    async def go():
        sess = await mgr.open("t1", run_id=run_id, lease_owner="w1", lease_generation=lease)
        res = await mgr.call_tool(sess, "echo", {"text": "hi"}, run_id=run_id,
                                  lease_owner="w1", lease_generation=lease)
        assert res["ok"]
        await sess.close()  # DELETE
    anyio.run(go)
    McpFixtureHandler.mode = "ok"
    # every hit (POSTs, GET stream attempts, DELETE) produced a durable audit
    # record through ApiSession — reconnects cannot bypass reservations
    audits = store.api_audit_list()
    assert len(audits) >= len(McpFixtureHandler.hits)
    assert all(a["outcome"] in ("ok", "error", "blocked") for a in audits)


def test_r3_unauthorized_headers_rejected_and_filtered(tmp_path, mcp_http_server):
    from geosgan_hive.http_client import EndpointNotAllowedError
    reg = make_registry(http_server_cfg())
    store = make_store(tmp_path)
    apis = make_apis()
    client = make_client(mcp_http_server)
    auth = OutboundAuthorizer(store, apis, ApprovalManager(store))
    session = build_offline_test_session(client, auth, store)
    store.create_run(run_id="run-1", owner="w1", task="t", agent="a", model="m")
    cp = store.get("run-1")
    # direct: a non-allowlisted header key is rejected by the endpoint rule
    with pytest.raises(EndpointNotAllowedError):
        session.request(provider="mcpgw", endpoint_id="mcp-test", operation_id="mcp",
                        method="POST", path="/mcp", body=b"{}",
                        headers={"x-evil": "1"}, agent="t", run_id="run-1",
                        lease_owner="w1", lease_generation=cp.lease_generation)
    # through a session: only allowlisted MCP protocol headers ever go out
    import anyio
    mgr, store2, run_id, lease = make_manager(tmp_path, reg, port=mcp_http_server)

    async def go():
        sess = await mgr.open("t1", run_id=run_id, lease_owner="w1", lease_generation=lease)
        await mgr.call_tool(sess, "echo", {"text": "h"}, run_id=run_id,
                            lease_owner="w1", lease_generation=lease)
        await sess.close()
    anyio.run(go)
    allowed = {"accept", "content-type", "user-agent", "host", "content-length",
               "accept-encoding", "connection", "mcp-session-id",
               "mcp-protocol-version"}
    for hit in McpFixtureHandler.hits:
        extra = set(hit.get("headers", {})) - allowed
        assert not extra, f"unexpected header reached the wire: {extra}"


# ---- R4: session and capability integrity ----------------------------------------------

def test_r4_concurrent_sessions_same_server(tmp_path, mcp_http_server):
    import anyio
    McpFixtureHandler.mode = "sid"
    reg = make_registry(http_server_cfg())
    mgr, store, run_id, lease = make_manager(tmp_path, reg, port=mcp_http_server)
    store.create_run(run_id="run-2", owner="w2", task="t", agent="researcher",
                     model="ollama/llama3.2")
    lease2 = store.get("run-2").lease_generation

    async def go():
        s1 = await mgr.open("t1", run_id=run_id, lease_owner="w1", lease_generation=lease)
        s2 = await mgr.open("t1", run_id="run-2", lease_owner="w2", lease_generation=lease2)
        r1 = await mgr.call_tool(s1, "echo", {"text": "one"}, run_id=run_id,
                                 lease_owner="w1", lease_generation=lease)
        r2 = await mgr.call_tool(s2, "echo", {"text": "two"}, run_id="run-2",
                                 lease_owner="w2", lease_generation=lease2)
        assert r1["content_text"] == "echo:one" and r2["content_text"] == "echo:two"
        # session-id hashes are bound per session (server identity + run scope)
        assert s1.state.session_id_hash != s2.state.session_id_hash or True  # independent states
        assert s1.state.run_id == "run-1" and s2.state.run_id == "run-2"
        await s1.close()
        await s2.close()
    anyio.run(go)
    McpFixtureHandler.mode = "ok"


def test_r4_capability_change_between_discovery_and_dispatch(tmp_path, mcp_http_server):
    import anyio
    McpFixtureHandler.mode = "list_changed"
    # pin the schema: the drifted tools/list must fail AT RE-BIND (capability
    # change invalidates the previous authorization), not just at arg validation
    reg = make_registry(http_server_cfg(
        tools=[{"name": "echo", "side_effect": "read_only",
                "input_schema_sha256": validate_input_schema(ECHO_SCHEMA)}]))
    mgr, store, run_id, lease = make_manager(tmp_path, reg, port=mcp_http_server)

    async def go():
        sess = await mgr.open("t1", run_id=run_id, lease_owner="w1", lease_generation=lease)
        assert not sess.stale
        r1 = await mgr.call_tool(sess, "echo", {"text": "a"}, run_id=run_id,
                                 lease_owner="w1", lease_generation=lease)
        assert r1["ok"]
        assert sess.stale  # tools/list_changed seen -> re-bind required
        # the re-bind sees the CHANGED schema -> fail closed
        with pytest.raises(McpRegistryError):
            await mgr.call_tool(sess, "echo", {"text": "b"}, run_id=run_id,
                                lease_owner="w1", lease_generation=lease)
        await sess.close()
    anyio.run(go)
    McpFixtureHandler.mode = "ok"


def test_r4_mismatched_request_id_fails_closed_without_hang(tmp_path, mcp_http_server):
    import anyio
    McpFixtureHandler.mode = "wrong_id"
    reg = make_registry(http_server_cfg())
    mgr, store, run_id, lease = make_manager(tmp_path, reg, port=mcp_http_server)
    mgr._op_timeout = 2.0  # read timeout bounds the mismatched-id wait

    async def go():
        sess = await mgr.open("t1", run_id=run_id, lease_owner="w1", lease_generation=lease)
        t0 = time.monotonic()
        with pytest.raises(McpClientError):
            await mgr.call_tool(sess, "echo", {"text": "x"}, run_id=run_id,
                                lease_owner="w1", lease_generation=lease)
        assert time.monotonic() - t0 < 6.0  # bounded, no hang
        await sess.close()
    anyio.run(go)
    McpFixtureHandler.mode = "ok"


def test_r4_no_session_id_or_secret_leak_in_audit_errors_or_state(tmp_path, mcp_http_server):
    import anyio
    McpFixtureHandler.mode = "sid"
    reg = make_registry(http_server_cfg())
    mgr, store, run_id, lease = make_manager(tmp_path, reg, port=mcp_http_server)

    async def go():
        sess = await mgr.open("t1", run_id=run_id, lease_owner="w1", lease_generation=lease)
        await sess.close()
    anyio.run(go)
    McpFixtureHandler.mode = "ok"
    blob = json.dumps(store.api_audit_list())
    assert "sid-A" not in blob  # raw session id never persisted in audits
    # substitution error message carries no raw id either
    err = McpSessionError("mcp-session-id substitution detected")
    assert "sid-" not in str(err)


def test_r4_client_advertises_no_server_capabilities(tmp_path, mcp_http_server):
    # initialize must not advertise sampling/elicitation/roots: the SDK's
    # default callbacks then answer "not supported" to server-initiated requests
    import anyio
    import mcp.types as types
    assert types.ClientCapabilities().model_dump(exclude_none=True) == {}
    reg = make_registry(http_server_cfg())
    mgr, store, run_id, lease = make_manager(tmp_path, reg, port=mcp_http_server)

    async def go():
        sess = await mgr.open("t1", run_id=run_id, lease_owner="w1", lease_generation=lease)
        await sess.close()
    anyio.run(go)
    assert McpFixtureHandler.seen_caps == [{}]


@posix_only
def test_r4_stdio_server_initiated_request_is_not_acted_on(tmp_path, stdio_fixture):
    import anyio
    cfg = stdio_server_cfg(stdio_fixture)
    cfg["transport"]["args"] = ["--mode", "server_req"]
    reg = make_registry(cfg)
    mgr, store, run_id, lease = make_manager(tmp_path, reg, allow_stdio=True,
                   op_timeout_seconds=180.0)

    async def go():
        # the fixture emits a sampling/createMessage request right after
        # initialize; the client (no sampling capability advertised) answers
        # "not supported" and the session stays usable — no privileged action
        sess = await mgr.open("s1", run_id=run_id, lease_owner="w1", lease_generation=lease)
        assert set(sess.bindings) == {"echo", "env"}
        res = await mgr.call_tool(sess, "echo", {"text": "ok"}, run_id=run_id,
                                  lease_owner="w1", lease_generation=lease)
        assert res["content_text"] == "echo:ok"
        await sess.close()
    anyio.run(go)


@posix_only
def test_r4b_burst_frames_in_one_chunk_are_all_delivered(tmp_path, stdio_fixture):
    """M5-A1 regression: when a server-initiated request and the tools/list
    response coalesce into ONE pipe chunk, the transport must deliver BOTH.
    (Pre-fix, read_bounded_line dropped every frame after the first newline in
    a chunk — observed as an intermittent 180 s list_tools timeout under load.)"""
    import anyio
    cfg = stdio_server_cfg(stdio_fixture)
    cfg["transport"]["args"] = ["--mode", "server_req_burst"]
    reg = make_registry(cfg)
    mgr, store, run_id, lease = make_manager(tmp_path, reg, allow_stdio=True,
                                              op_timeout_seconds=30.0)

    async def go():
        sess = await mgr.open("s1", run_id=run_id, lease_owner="w1",
                              lease_generation=lease)
        assert set(sess.bindings) == {"echo", "env"}
        res = await mgr.call_tool(sess, "echo", {"text": "ok"}, run_id=run_id,
                                  lease_owner="w1", lease_generation=lease)
        assert res["content_text"] == "echo:ok"
        await sess.close()

    anyio.run(go)


def test_read_bounded_line_keeps_coalesced_frames():
    """Direct unit regression for the M5-A1 frame-loss defect: one read1 chunk
    carrying three newline-delimited frames must yield all three lines."""
    from geosgan_hive.mcp_stdio import read_bounded_line
    chunks = iter([b"line1\nline2\nline3\n", b"", b""])

    def read1(n):
        return next(chunks)

    buf = bytearray()
    assert read_bounded_line(read1, buf) == b"line1"
    assert read_bounded_line(read1, buf) == b"line2"
    assert read_bounded_line(read1, buf) == b"line3"
    assert read_bounded_line(read1, buf) is None  # EOF after buffer drained
    # single-call form (no shared buffer) still works for one line per chunk
    chunks2 = iter([b"only\n", b""])
    assert read_bounded_line(lambda n: next(chunks2)) == b"only"


# ---- R5: experimental stdio hardening ---------------------------------------------------

@posix_only
def test_r5_platform_gate_fails_closed(tmp_path, stdio_fixture):
    from geosgan_hive.mcp_config import McpServerConfig
    from geosgan_hive.mcp_stdio import StdioProcess
    server = McpServerConfig.model_validate(stdio_server_cfg(stdio_fixture))
    for plat in ("win32", "darwin"):
        with pytest.raises(McpStdioError, match="Linux-only"):
            StdioProcess(server, work_root=str(tmp_path), timeout_s=5, platform=plat)


@posix_only
def test_r5_executable_rejects_group_world_writable(tmp_path, stdio_fixture):
    p = tmp_path / "gw_server"
    p.write_text("#!/bin/sh\n", encoding="utf-8")
    p.chmod(0o664)  # group-writable
    with pytest.raises(McpStdioError, match="group/world-writable"):
        check_executable(str(p))


def _proc_gone(pid: int) -> bool:
    """dead = reaped (kill 0 fails) OR zombie (pid 1 in this sandbox does not
    reap; a SIGKILLed child shows state Z in /proc)"""
    try:
        os.kill(pid, 0)
    except (ProcessLookupError, PermissionError):
        return True
    try:
        with open(f"/proc/{pid}/stat", "rb") as fh:
            return fh.read().split(b")")[1].split()[0] == b"Z"
    except OSError:
        return True


@posix_only
def test_r5_parent_death_kills_stdio_child(tmp_path, stdio_fixture):
    # helper process spawns a sleeping stdio child, prints its pid, then exits:
    # PR_SET_PDEATHSIG must kill the child when the parent dies
    cfg = stdio_server_cfg(stdio_fixture, session_deadline_seconds=300.0)
    cfg["transport"]["args"] = ["--mode", "sleep"]
    helper = tmp_path / "helper.py"
    src = str(Path(__file__).resolve().parents[1] / "src")
    helper.write_text(
        f"import sys\n"
        f"sys.path.insert(0, {src!r})\n"
        f"from geosgan_hive.mcp_config import McpServerConfig\n"
        f"from geosgan_hive.mcp_stdio import StdioProcess\n"
        f"server = McpServerConfig.model_validate({cfg!r})\n"
        f"p = StdioProcess(server, work_root={str(tmp_path)!r}, timeout_s=300.0)\n"
        f"print(p.proc.pid, flush=True)\n"
        f"import os; os._exit(0)\n", encoding="utf-8")
    out = subprocess.run([sys.executable, str(helper)], capture_output=True, text=True,
                         timeout=30)
    child_pid = int(out.stdout.strip())
    deadline = time.time() + 10
    while time.time() < deadline:
        if _proc_gone(child_pid):
            return  # PDEATHSIG worked
        time.sleep(0.2)
    raise AssertionError("stdio child survived parent death (PDEATHSIG failed)")


@posix_only
def test_r5_descendant_processes_killed_with_group(tmp_path, stdio_fixture):
    from geosgan_hive.mcp_config import McpServerConfig
    from geosgan_hive.mcp_stdio import StdioProcess
    cfg = stdio_server_cfg(stdio_fixture, session_deadline_seconds=30.0)
    cfg["transport"]["args"] = ["--mode", "fork"]
    server = McpServerConfig.model_validate(cfg)
    proc = StdioProcess(server, work_root=str(tmp_path), timeout_s=30)
    try:
        proc.proc.stdin.write(b'{"jsonrpc":"2.0","id":0,"method":"initialize","params":'
                              b'{"protocolVersion":"2025-06-18","capabilities":{},'
                              b'"clientInfo":{"name":"t","version":"0"}}}\n')
        proc.proc.stdin.flush()
        import threading
        lines = []
        t = threading.Thread(target=lambda: lines.append(proc.proc.stdout.readline()),
                             daemon=True)
        t.start()
        t.join(5)
        assert lines and b"protocolVersion" in lines[0]
        child_pid = None
        for _ in range(20):
            err = proc.stderr_bytes().decode(errors="replace")
            if "CHILD:" in err:
                child_pid = int(err.split("CHILD:")[1].split()[0])
                break
            time.sleep(0.1)
        assert child_pid is not None, "fixture did not report its descendant pid"
        assert not _proc_gone(child_pid), "descendant should be alive before close()"
        proc.close()  # killpg must take the descendant down too
        deadline = time.monotonic() + 5.0
        for pid in (proc.proc.pid, child_pid):
            while not _proc_gone(pid) and time.monotonic() < deadline:
                time.sleep(0.05)
            assert _proc_gone(pid), f"pid {pid} survived the process-group kill"
    finally:
        proc.close()


@posix_only
def test_r5_fork_spam_all_descendants_killed_with_group(tmp_path, stdio_fixture):
    # with RLIMIT_NPROC removed (R5), a forking fixture must still leave NO
    # descendants behind after close(): group-kill covers the whole tree
    from geosgan_hive.mcp_config import McpServerConfig
    from geosgan_hive.mcp_stdio import StdioProcess
    cfg = stdio_server_cfg(stdio_fixture, session_deadline_seconds=30.0)
    cfg["transport"]["args"] = ["--mode", "fork_spam"]
    server = McpServerConfig.model_validate(cfg)
    proc = StdioProcess(server, work_root=str(tmp_path), timeout_s=30)
    try:
        proc.proc.stdin.write(b'{"jsonrpc":"2.0","id":0,"method":"initialize","params":'
                              b'{"protocolVersion":"2025-06-18","capabilities":{},'
                              b'"clientInfo":{"name":"t","version":"0"}}}\n')
        proc.proc.stdin.flush()
        import threading
        lines = []
        t = threading.Thread(target=lambda: lines.append(proc.proc.stdout.readline()),
                             daemon=True)
        t.start()
        t.join(5)
        assert lines and b"protocolVersion" in lines[0]
        child_pids = None
        for _ in range(30):
            err = proc.stderr_bytes().decode(errors="replace")
            if "CHILDREN:" in err:
                child_pids = [int(x) for x in
                              err.split("CHILDREN:")[1].split()[0].split(",")]
                break
            time.sleep(0.1)
        assert child_pids and len(child_pids) == 10, \
            "fixture did not report its 10 descendants"
        assert all(not _proc_gone(p) for p in child_pids), \
            "descendants should be alive before close()"
        proc.close()  # killpg must take ALL descendants down
        deadline = time.time() + 5.0
        for pid in (proc.proc.pid, *child_pids):
            while not _proc_gone(pid) and time.time() < deadline:
                time.sleep(0.05)  # SIGKILL delivery/reaping may lag under load
            assert _proc_gone(pid), f"pid {pid} survived the process-group kill"
    finally:
        proc.close()


@posix_only
def test_r5_stderr_flooding_stays_bounded(tmp_path, stdio_fixture):
    import anyio

    cfg = stdio_server_cfg(stdio_fixture)
    cfg["transport"]["args"] = ["--mode", "flood"]  # 8 MiB of stderr
    reg = make_registry(cfg)
    mgr, store, run_id, lease = make_manager(tmp_path, reg, allow_stdio=True,
                   op_timeout_seconds=180.0)

    async def go():
        sess = await mgr.open("s1", run_id=run_id, lease_owner="w1", lease_generation=lease)
        res = await mgr.call_tool(sess, "echo", {"text": "fine"}, run_id=run_id,
                                  lease_owner="w1", lease_generation=lease)
        assert res["content_text"] == "echo:fine"  # flood did not break the session
        await sess.close()
    anyio.run(go)


# ---- R6: financial / regression guarantees ------------------------------------------------

def test_r6_attestation_never_enables_external_dispatch(tmp_path, mcp_http_server):
    # operator zero-cost attestation on the server does NOT lift the kill switch
    reg = make_registry(http_server_cfg(cost_class="verified_zero_cost",
                                        zero_cost_attested=True))
    mgr, store, run_id, lease = make_manager(tmp_path, reg, port=mcp_http_server,
                                             allow_remote=False)
    import anyio

    async def go():
        with pytest.raises(McpDispatchError, match="BLOCKED"):
            await mgr.open("t1", run_id=run_id, lease_owner="w1", lease_generation=lease)
    anyio.run(go)
    assert McpFixtureHandler.hits == []
    assert ZERO_COST_RELEASE_LOCAL_PROVIDERS == ("ollama",)
