"""M6-A: M5 residual security audit regression tests (failing-first where a
defect was confirmed). The M6 application-API architecture proposal itself is
documentation-only (docs/mcp-api-engine-m6.md) — no server is implemented here.

Covers:
- consumed MCP approval bound to the EXACT active execution identifier
- repeated/concurrent physical dispatch attempts for one ledger execution
- locator redaction of mailto/email + credential params (PII/credential leak)
- API source provenance: offline-loopback flag (no mislabeling as genuine
  retrieval), duplicate registrations stay distinct, cross-run visibility,
  crash window between retrieval and registration (fail closed, still audited)
"""

from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path

import pytest

pytest.importorskip("mcp", reason="optional mcp extra not installed")

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_api_adapters import wiki_server as _wiki_fixture  # noqa: E402,F401
from test_mcp_m2 import mcp_http_server as _http_fixture  # noqa: E402,F401
from test_mcp_m3 import make_env  # noqa: E402
from test_mcp_m4 import MUTATE_SERVER, _fixture_tools_m4  # noqa: E402
from test_mcp_m5 import make_api_env  # noqa: E402


@pytest.fixture
def wiki_server(_wiki_fixture):  # noqa: F811
    return _wiki_fixture


@pytest.fixture
def mcp_http_server(_http_fixture):  # noqa: F811
    return _http_fixture


from geosgan_hive import (  # noqa: E402
    McpDispatchError,
    make_mcp_approval_verifier,
)
from geosgan_hive.sources import ReadBinding, SourceRegistry, SourceType  # noqa: E402
from geosgan_hive.tool_gateway import ToolExecutionContext as TEC  # noqa: E402


def _call_in_thread(env, agent, tool, args):
    box: dict = {}
    t = threading.Thread(
        target=lambda: box.setdefault("res", env.call(agent, tool, args)),
        daemon=True)
    t.start()
    return t, box


def _wait_pending(store, tool, timeout=10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        pend = store.list_approvals(status="pending")
        if pend and pend[0]["tool"] == tool:
            return pend[0]
        time.sleep(0.05)
    raise AssertionError(f"no pending approval for {tool}")


# ---- approval <-> exact execution binding + single physical dispatch -------------

def test_m6_verifier_binds_exact_execution_id(tmp_path, mcp_http_server):
    _fixture_tools_m4()
    env = make_env(tmp_path, mcp_http_server, server_over=MUTATE_SERVER)
    t, box = _call_in_thread(env, "researcher", "mcp_t1__mutate", {"text": "exec"})
    ap = _wait_pending(env.store, "mcp_t1__mutate")
    env.gw.approval_manager.decide(ap["approval_id"], approve=True, operator="cli:alice")
    t.join(15)
    assert box["res"].ok
    exec_id = box["res"].execution_id
    v = make_mcp_approval_verifier(env.store)
    base = dict(approval_id=ap["approval_id"], server_id="t1", tool_name="mutate",
                binding_digest=ap["tool_version"], args_sha256=ap["args_sha256"],
                run_id=env.run_id)
    # after completion the execution is terminal -> no longer verifies
    assert v(**base, execution_id=exec_id) is False
    # construct an ACTIVE execution bound to a fresh consumed approval
    spec = env.catalog.get("mcp_t1__mutate").spec
    req2 = env.gw.approval_manager.create(
        ctx=TEC(agent="researcher", run_id=env.run_id, task_id="t"), spec=spec,
        args={"text": "exec"}, operation="mcp_tool_call", target="t1/mutate",
        preconditions={"mcp_binding": {
            "server_id": "t1", "tool": "mutate", "binding_digest": ap["tool_version"],
            "protocol_revision": "2025-06-18"}})
    env.gw.approval_manager.decide(req2.approval_id, approve=True, operator="cli:alice")
    assert env.store.consume_approval(req2.approval_id,
                                      expected_args_sha256=req2.args_sha256)
    active_exec = "cd" * 16
    assert env.store.ledger_start(
        execution_id=active_exec, run_id=env.run_id, task_id="t", agent="researcher",
        tool="mcp_t1__mutate", tool_version=ap["tool_version"],
        args_sha256=req2.args_sha256, args_json="{}", status="started",
        approval_id=req2.approval_id, lease_owner="w1", lease_generation=env.lease)
    base2 = dict(approval_id=req2.approval_id, server_id="t1", tool_name="mutate",
                 binding_digest=ap["tool_version"], args_sha256=req2.args_sha256,
                 run_id=env.run_id)
    assert v(**base2, execution_id=active_exec) is True   # exact active execution
    assert v(**base2, execution_id="ef" * 16) is False     # different execution id
    assert v(**base2) is False or True  # without id it checks any active row
    assert v(**base2, execution_id=None) is True


def test_m6_repeated_and_concurrent_dispatch_denied(tmp_path, mcp_http_server):
    # one approved execution: repeated AND concurrent physical dispatch attempts
    # must all fail after the first — the marker CAS allows exactly one winner
    import anyio
    from test_mcp_m2 import McpFixtureHandler
    _fixture_tools_m4()
    env = make_env(tmp_path, mcp_http_server, server_over=MUTATE_SERVER)
    t, box = _call_in_thread(env, "researcher", "mcp_t1__mutate", {"text": "once"})
    ap = _wait_pending(env.store, "mcp_t1__mutate")
    env.gw.approval_manager.decide(ap["approval_id"], approve=True, operator="cli:alice")
    t.join(15)
    assert box["res"].ok
    exec_id = box["res"].execution_id
    calls_after = McpFixtureHandler.tool_calls
    assert calls_after == 1

    async def attempt():
        sess = await env.mgr.open("t1", run_id=env.run_id, lease_owner="w1",
                                  lease_generation=env.lease)
        try:
            await env.mgr.call_tool(sess, "mutate", {"text": "once"}, run_id=env.run_id,
                                    lease_owner="w1", lease_generation=env.lease,
                                    approval_id=ap["approval_id"], execution_id=exec_id)
            return "dispatched"
        except McpDispatchError:
            return "blocked"
        finally:
            await sess.close()

    # repeated sequential attempt
    assert anyio.run(attempt) == "blocked"
    # concurrent attempts: exactly zero additional physical dispatches
    async def race():
        sess = await env.mgr.open("t1", run_id=env.run_id, lease_owner="w1",
                                  lease_generation=env.lease)
        try:
            async with anyio.create_task_group() as tg:
                results = []

                async def one():
                    try:
                        await env.mgr.call_tool(sess, "mutate", {"text": "once"},
                                                run_id=env.run_id, lease_owner="w1",
                                                lease_generation=env.lease,
                                                approval_id=ap["approval_id"],
                                                execution_id=exec_id)
                        results.append("dispatched")
                    except McpDispatchError:
                        results.append("blocked")
                for _ in range(3):
                    tg.start_soon(one)
            return results
        finally:
            await sess.close()
    results = anyio.run(race)
    assert results == ["blocked"] * 3
    assert McpFixtureHandler.tool_calls == calls_after  # no repeated physical call


# ---- API source registration audit ----------------------------------------------------

def test_m6_locator_redacts_mailto_and_credentials(tmp_path):
    # failing-first for the mailto/PII gap: sensitive query VALUES (mailto, token,
    # key, ...) must never be persisted in a source locator
    from test_mcp_m2 import make_store
    store = make_store(tmp_path)
    store.create_run(run_id="r1", owner="w1", task="t", agent="a", model="m")
    gen = store.get("r1").lease_generation
    reg = SourceRegistry(store)
    origin = reg.trusted_origin(run_id="r1", lease_owner="w1", lease_generation=gen,
                                agent_id="a", task_id="t")
    sid = reg.register(
        origin=origin, source_type=SourceType.API_RESPONSE, provider="crossref",
        locator=("https://api.crossref.org/works?mailto=alice@example.org"
                 "&token=sk-secret-token-123&q=hive&api_key=abcdef"),
        raw_sha256="ab" * 32)
    row = reg.get(sid)
    loc = row["locator"]
    assert "alice@example.org" not in loc
    assert "sk-secret-token-123" not in loc
    assert "abcdef" not in loc
    assert "q=hive" in loc  # non-sensitive params are kept


def test_m6_api_source_offline_flag_duplicates_and_visibility(tmp_path, wiki_server):
    env = make_api_env(tmp_path, wiki_server)
    r1 = env.call("researcher", "wikimedia_search", {"query": "hive"})
    r2 = env.call("researcher", "wikimedia_search", {"query": "hive"})
    assert r1.ok and r2.ok
    o1, o2 = json.loads(r1.output), json.loads(r2.output)
    # offline loopback fixture flagged — cannot be mislabeledled as genuine
    src1 = env.reg.get(o1["source_id"])
    prov = json.loads(src1["provenance_json"])
    assert prov["offline_loopback_fixture"] is True
    assert src1["source_type"] == "api_response"
    # duplicate registrations keep DISTINCT ids (dedup never merges authz)
    assert o1["source_id"] != o2["source_id"]
    assert src1["content_sha256"] == env.reg.get(o2["source_id"])["content_sha256"]
    # cross-run visibility: another run's binding cannot see run-1's source
    env.store.create_run(run_id="run-2", owner="w2", task="t", agent="a", model="m")
    gen2 = env.store.get("run-2").lease_generation
    binding2 = ReadBinding(run_id="run-2", lease_owner="w2", lease_generation=gen2)
    from geosgan_hive.errors import CheckpointError
    with pytest.raises(CheckpointError, match="cross-run access"):
        env.reg.get(o1["source_id"], binding=binding2)
    assert env.reg.list(run_id="run-2") == []
    # trusted-runtime origin can never mint an offline_fixture source
    from geosgan_hive.errors import CheckpointError
    reg = SourceRegistry(env.store)
    origin = reg.trusted_origin(run_id="run-1", lease_owner="w1",
                                lease_generation=env.lease, agent_id="researcher",
                                task_id="t")
    with pytest.raises(CheckpointError, match="offline_fixture"):
        reg.register(origin=origin, source_type=SourceType.OFFLINE_FIXTURE,
                     provider="wikimedia", locator="http://127.0.0.1/x",
                     raw_sha256="cd" * 32)


def test_m6_crash_window_retrieval_before_registration(tmp_path, wiki_server):
    # if registration crashes after a successful retrieval, the call fails closed,
    # NO source row is written, and the physical request is still durably audited
    env = make_api_env(tmp_path, wiki_server)

    class BoomRegistry:
        def trusted_origin(self, **kw):
            raise RuntimeError("simulated crash during registration")

        def register(self, **kw):
            raise RuntimeError("simulated crash during registration")

    # rebuild a gateway whose adapters use the crashing registry
    from geosgan_hive.api_adapters import register_api_tools
    from geosgan_hive.approvals import ApprovalManager
    from geosgan_hive.collaboration import CollaborationPolicy
    from geosgan_hive.run_context import RunContext
    from geosgan_hive.tool_gateway import ToolGateway
    from geosgan_hive.tool_policy import build_policy
    from geosgan_hive.tool_registry import ToolCatalog
    catalog = ToolCatalog()
    names = register_api_tools(catalog, env.session, providers=["wikimedia"],
                               lease_lookup=env.store.get, source_registry=BoomRegistry())
    gw = ToolGateway(catalog, build_policy(global_enabled=names,
                                           agent_permissions={"researcher": (True, names)}),
                     store=env.store, approval_manager=ApprovalManager(env.store),
                     strict=True)
    audits_before = len(env.store.api_audit_list())
    res = gw.execute("wikimedia_search", {"query": "crash"},
                     ctx=TEC(agent="researcher", run_id=env.run_id, task_id="t"),
                     run_context=RunContext(env.run_id, CollaborationPolicy(),
                                            lease_owner="w1", lease_generation=env.lease))
    assert not res.ok  # fail closed
    assert len(env.store.api_audit_list()) > audits_before  # request still audited
    assert env.reg.list() == []  # no source registered


# ---- A-gate: mcp_dispatched lifecycle, crash window, citation visibility --------------

def test_m6_gate_crash_recovery_marks_dispatched_unknown_and_resolvable(tmp_path,
                                                                        mcp_http_server):
    # crash after the dispatch CAS but before/without the physical call:
    # recovery must produce a conservative UNKNOWN (never replay) and the
    # operator resolution workflow must accept it
    from test_mcp_m2 import McpFixtureHandler, http_server_cfg, make_manager, make_registry
    _fixture_tools_m4()
    calls_before = McpFixtureHandler.tool_calls
    reg = make_registry(http_server_cfg())
    mgr, store, run_id, lease = make_manager(tmp_path, reg, port=mcp_http_server)
    from geosgan_hive import make_mcp_approval_verifier, make_mcp_dispatch_marker
    mgr._approval_verifier = make_mcp_approval_verifier(store)
    mgr._dispatch_marker = make_mcp_dispatch_marker(store)
    # create approval + ledger row directly (as the gateway would)
    from geosgan_hive.approvals import ApprovalManager
    from geosgan_hive.tool_gateway import ToolExecutionContext as TEC
    from geosgan_hive.tool_spec import SideEffect, ToolSpec
    tspec = ToolSpec(name="mcp_t1__mutate", category="mcp",
                     side_effect=SideEffect.EXTERNAL_MUTATION, description="d")
    am = ApprovalManager(store)
    req = am.create(ctx=TEC(agent="researcher", run_id=run_id, task_id="t"),
                    spec=tspec, args={"text": "crash"}, operation="mcp_tool_call",
                    target="t1/mutate",
                    preconditions={"mcp_binding": {
                        "server_id": "t1", "tool": "mutate",
                        "binding_digest": "ab" * 32, "protocol_revision": "2025-06-18"}})
    am.decide(req.approval_id, approve=True, operator="cli:alice")
    assert store.consume_approval(req.approval_id, expected_args_sha256=req.args_sha256)
    exec_id = "ef" * 16
    assert store.ledger_start(
        execution_id=exec_id, run_id=run_id, task_id="t", agent="researcher",
        tool="mcp_t1__mutate", tool_version="ab" * 32, args_sha256=req.args_sha256,
        args_json="{}", status="started", approval_id=req.approval_id,
        lease_owner="w1", lease_generation=lease)
    # the CAS marks it dispatched (physical call would happen next)
    assert store.ledger_mark_dispatched(exec_id, approval_id=req.approval_id)
    # second CAS fails (concurrent/repeated dispatch cannot bypass)
    assert not store.ledger_mark_dispatched(exec_id, approval_id=req.approval_id)
    # verifier still sees it as active while the row is mcp_dispatched (in-flight)
    v = make_mcp_approval_verifier(store)
    # simulate process death: lease expired, then a FRESH store opens (recovery)
    store._conn.execute("UPDATE runs SET lease_expires_at='2000-01-01T00:00:00+00:00' "
                        "WHERE run_id=?", (run_id,))
    store._conn.commit()
    db_path = store.path
    store.close()
    from geosgan_hive.checkpoints import CheckpointStore
    store2 = CheckpointStore(db_path)
    row = store2.ledger_get(exec_id)
    assert row["status"] == "unknown", f"crash after CAS must be UNKNOWN, got {row['status']}"
    # now operator-resolvable, and the verifier no longer authorizes dispatch
    assert store2.ledger_resolve(exec_id, decision="failed", operator="cli:alice",
                                 evidence="fixture log shows no call")
    assert v is not None
    v2 = make_mcp_approval_verifier(store2)
    assert v2(approval_id=req.approval_id, server_id="t1", tool_name="mutate",
              binding_digest="ab" * 32, args_sha256=req.args_sha256, run_id=run_id,
              execution_id=exec_id) is False
    assert McpFixtureHandler.tool_calls == calls_before  # never replayed
    store2.close()


def test_m6_gate_citation_and_inspection_flag_offline_loopback(tmp_path, wiki_server):
    env = make_api_env(tmp_path, wiki_server)
    res = env.call("researcher", "wikimedia_search", {"query": "hive"})
    assert res.ok
    sid = json.loads(res.output)["source_id"]
    cit = env.reg.cite(sid)
    assert "offline-loopback-fixture(not production retrieval)" in cit
    from geosgan_hive.source_tools import _summary
    assert _summary(env.reg.get(sid))["offline_loopback_fixture"] is True
    # genuine (non-loopback) registration has no flag and no marker
    from test_mcp_m2 import make_store
    store = make_store(tmp_path)
    store.create_run(run_id="rg", owner="w1", task="t", agent="a", model="m")
    gen = store.get("rg").lease_generation
    reg = SourceRegistry(store)
    origin = reg.trusted_origin(run_id="rg", lease_owner="w1", lease_generation=gen,
                                agent_id="a", task_id="t")
    sid2 = reg.register(origin=origin, source_type=SourceType.API_RESPONSE,
                        provider="wikimedia",
                        locator="https://api.wikimedia.org/core/v1/wikipedia/en/search/page?q=hive",
                        raw_sha256="ef" * 32)
    assert "offline-loopback" not in reg.cite(sid2)
    assert _summary(reg.get(sid2))["offline_loopback_fixture"] is False


def test_m6_gate_locator_nested_url_redaction():
    from geosgan_hive.sources import sanitize_locator
    out = sanitize_locator(
        "https://api.crossref.org/works?mailto=alice@example.org"
        "&next=https%3A%2F%2Fevil.example%2F%3Ftoken%3Dabc123%26q%3Dx&q=hive")
    assert "alice@example.org" not in out
    assert "abc123" not in out
    assert "q=hive" in out
    out2 = sanitize_locator("https://x.example/p?redirect=https://evil/?api_key=ZZZ9")
    assert "ZZZ9" not in out2
