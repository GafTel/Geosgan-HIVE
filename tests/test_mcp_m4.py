"""M4 (v0.9.0): durable MCP approvals + execution safety + M3 residual audit.

Reuses the M2 loopback fixtures and the M3 gateway wiring. Covers:

A. residual audit — jsonschema error messages never contain argument values;
   durable byte budgets charge the conservative reserved max (the audit
   bytes_out delta is telemetry-only); the rebind lock serializes the whole
   dispatch so a stale capability cannot execute after a visible change.
B/C. durable approval integration — full offline lifecycle (request -> suspend
   without dispatch -> operator inspect -> approve -> revalidate -> atomic
   consume + ledger start -> dispatch at most once -> persisted result/audit),
   bound to run/task/agent, server+transport identity, protocol revision, tool
   version (binding digest), canonical args digest, side-effect class, cost
   class+evidence, policy version, expiry and execution id.
D. crash recovery — no auto-replay of uncertain effects; single-use consumption.
F. adversarial — modified args, capability drift, expired approval, concurrent
   consumption, cross-agent/cross-run substitution, lease loss, denied costs,
   production activation bypass.
G. resource efficiency — no SDK import without MCP use, no lingering threads.
"""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from datetime import timedelta
from pathlib import Path

import pytest

pytest.importorskip("mcp", reason="optional mcp extra not installed")

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_mcp_m2 import (  # noqa: E402
    ECHO_SCHEMA,
    ECHO_TOOL,
    McpFixtureHandler,
    http_server_cfg,
    make_manager,
    make_registry,
)
from test_mcp_m2 import mcp_http_server as _http_fixture  # noqa: E402,F401
from test_mcp_m3 import _fixture_tools, make_env  # noqa: E402


@pytest.fixture
def mcp_http_server(_http_fixture):  # noqa: F811
    return _http_fixture


from geosgan_hive import (  # noqa: E402
    UNTRUSTED_MCP_OUTPUT,
    McpArgsError,
    McpDispatchError,
    McpProtocolError,
    McpRegistryError,
    make_mcp_approval_verifier,
)
from geosgan_hive.mcp_args import validate_tool_args  # noqa: E402
from geosgan_hive.tool_spec import args_sha256  # noqa: E402

MUTATE_SERVER = {"tools": [
    {"name": "echo", "side_effect": "read_only"},
    {"name": "mutate", "side_effect": "local_mutation"},
]}

MUTATE_TOOL = {"name": "mutate", "description": "untrusted fixture tool",
               "inputSchema": ECHO_SCHEMA}


def _fixture_tools_m4():
    """Fixture reports echo + mutate (both with the echo schema)."""
    McpFixtureHandler.tools = [ECHO_TOOL, MUTATE_TOOL]


def _call_in_thread(env, agent, tool, args):
    """Run a gateway call in a daemon thread; returns (thread, box)."""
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


# ---- A: residual audit -------------------------------------------------------------

def test_m4_args_error_never_contains_argument_values():
    # failing-first for the jsonschema message leak: exc.message quotes the
    # offending VALUE ("'sk-...' is too short"), absolute_path carries keys
    secret = "sk-live-secret-value-987654321"
    schema = {"type": "object",
              "properties": {"text": {"type": "string", "minLength": 40}},
              "required": ["text"], "additionalProperties": False}
    with pytest.raises(McpArgsError) as ei:
        validate_tool_args(schema, {"text": secret})
    assert secret not in str(ei.value)
    assert secret not in repr(ei.value)
    with pytest.raises(McpArgsError) as ei2:
        validate_tool_args(schema, {"text": 12345})
    assert "12345" not in str(ei2.value)
    # valid args still pass
    assert validate_tool_args(schema, {"text": "x" * 50}) == {"text": "x" * 50}


def test_m4_durable_byte_budget_charges_conservative_max_not_telemetry(
        tmp_path, mcp_http_server):
    # M4 A: the audit bytes_out is a resp.read()-delta and can undercount body
    # bytes that arrived with the headers (telemetry only). The DURABLE budget
    # must charge the full reserved max_wire_bytes, increment-only — so the
    # telemetry undercount can never weaken cumulative byte budgets.
    import anyio

    McpFixtureHandler.mode = "trickle"
    reg = make_registry(http_server_cfg())
    max_wire = 1 << 20
    mgr, store, run_id, lease = make_manager(tmp_path, reg, port=mcp_http_server,
                                             limit_over={"max_wire_bytes": max_wire})

    async def go():
        sess = await mgr.open("t1", run_id=run_id, lease_owner="w1", lease_generation=lease)
        res = await mgr.call_tool(sess, "echo", {"text": "budget"}, run_id=run_id,
                                  lease_owner="w1", lease_generation=lease)
        assert res["ok"] and res["content_text"] == "echo:budget"
        await sess.close()
    anyio.run(go)
    McpFixtureHandler.mode = "ok"
    # every reservation charged the FULL conservative max, never the (possibly
    # undercounted) telemetry delta
    for row in store.api_usage_status(f"run:{run_id}"):
        if row["kind"] == "wire_bytes":
            assert row["used"] >= max_wire, \
                f"durable wire budget charged {row['used']} < reserved {max_wire}"
        if row["kind"] == "requests":
            assert row["used"] >= 1
    # enforcement cap is cumulative across partial reads (socketpair-level,
    # see test_mcp_m2.test_r3_limited_raw_trickle_cap_and_cancel_poll)


def test_m4_rebind_lock_serializes_whole_dispatch(tmp_path, mcp_http_server):
    # failing-first for the M3 A race: the rebind lock must be held across the
    # ENTIRE dispatch — a concurrent stale re-bind may not swap bindings while
    # an older binding is mid-flight. With mode slow_short, call A is in-flight
    # for ~1.2s; call B sets stale and removes the tool: B's re-bind must happen
    # only AFTER A completes (t_B >= t_A), and then fail closed.
    import anyio

    McpFixtureHandler.mode = "slow_short"
    reg = make_registry(http_server_cfg())
    mgr, store, run_id, lease = make_manager(tmp_path, reg, port=mcp_http_server)
    times: dict = {}

    async def go2():
        sess = await mgr.open("t1", run_id=run_id, lease_owner="w1", lease_generation=lease)

        async def call_a():
            r = await mgr.call_tool(sess, "echo", {"text": "a"}, run_id=run_id,
                                    lease_owner="w1", lease_generation=lease)
            times["a_done"] = time.monotonic()
            return r

        async def call_b():
            await anyio.sleep(0.3)
            sess.stale = True
            McpFixtureHandler.tools = []
            try:
                await mgr.call_tool(sess, "echo", {"text": "b"}, run_id=run_id,
                                    lease_owner="w1", lease_generation=lease)
                times["b"] = (None, time.monotonic())
            except Exception as exc:
                times["b"] = (exc, time.monotonic())

        async with anyio.create_task_group() as tg:
            async def run_a():
                times["a_result"] = await call_a()
            tg.start_soon(run_a)
            tg.start_soon(call_b)
        await sess.close()
    anyio.run(go2)
    McpFixtureHandler.mode = "ok"
    McpFixtureHandler.tools = [{"name": "echo", "description": "untrusted",
                                "inputSchema": {"type": "object",
                                                "additionalProperties": False}}]
    assert times["a_result"]["ok"]  # A completed with the binding current at its start
    exc_b, t_b = times["b"]
    assert isinstance(exc_b, (McpProtocolError, McpRegistryError)), \
        f"B must fail closed after re-bind, got {exc_b!r}"
    assert t_b >= times["a_done"] - 0.05, (
        f"re-bind happened while A was still dispatching "
        f"(t_B={t_b:.2f} < t_A={times['a_done']:.2f})")


# ---- B/C/F: durable approval lifecycle ----------------------------------------------

def test_m4_full_approval_lifecycle_end_to_end(tmp_path, mcp_http_server):
    _fixture_tools_m4()
    env = make_env(tmp_path, mcp_http_server, server_over=MUTATE_SERVER)
    assert "mcp_t1__mutate" in env.registered
    hits_before = len(McpFixtureHandler.hits)
    calls_before = McpFixtureHandler.tool_calls

    t, box = _call_in_thread(env, "researcher", "mcp_t1__mutate", {"text": "do it"})
    ap = _wait_pending(env.store, "mcp_t1__mutate")
    # 2. suspended without dispatch: no new fixture request, no tools/call
    assert len(McpFixtureHandler.hits) == hits_before
    assert McpFixtureHandler.tool_calls == calls_before
    # 3. operator inspects the exact authorization scope
    assert ap["run_id"] == env.run_id and ap["agent"] == "researcher"
    assert ap["tool"] == "mcp_t1__mutate"
    assert len(ap["tool_version"]) == 64  # capability binding digest
    assert ap["args_sha256"] == args_sha256({"text": "do it"})
    pre = json.loads(ap["preconditions_json"])
    mb = pre["mcp_binding"]
    assert mb["server_id"] == "t1"
    assert mb["transport_kind"] == "streamable_http"
    assert mb["protocol_revision"] == "2025-06-18"
    assert len(mb["server_identity"]) == 64 and len(mb["transport_identity"]) == 64
    assert mb["side_effect"] == "local_mutation"
    assert mb["cost"]["cost_class"] == "verified_zero_cost"
    assert mb["cost"]["zero_cost_attested"] is True
    assert len(mb["policy_version"]) > 0
    assert mb["binding_digest"] == ap["tool_version"]
    preview = env.gw.approval_manager.preview(ap["approval_id"])
    assert "mcp_t1__mutate" in preview and ap["args_sha256"] in preview
    # 4. operator approves
    env.gw.approval_manager.decide(ap["approval_id"], approve=True, operator="cli:alice")
    t.join(15)
    assert not t.is_alive()
    res = box["res"]
    # 7+8. executed at most once, result + audit persisted
    assert res.ok and res.status == "completed"
    assert UNTRUSTED_MCP_OUTPUT in res.output
    assert McpFixtureHandler.tool_calls == calls_before + 1  # exactly one dispatch
    row = env.store.get_approval(ap["approval_id"])
    assert row["status"] == "consumed" and row["consumed_at"]  # 6. single-use consume
    led = [r for r in env.store.ledger_list(run_id=env.run_id)
           if r["execution_id"] == res.execution_id]
    assert len(led) == 1 and led[0]["status"] == "completed"
    assert led[0]["approval_id"] == ap["approval_id"]
    assert led[0]["tool_version"] == ap["tool_version"] == mb["binding_digest"]
    assert led[0]["args_sha256"] == ap["args_sha256"]
    ev = [e for e in env.rc.events() if getattr(e, "metadata", {}).get("tool") == "mcp_t1__mutate"]
    assert ev and ev[-1].metadata.get("status") == "completed"


def test_m4_modified_args_cannot_dispatch(tmp_path, mcp_http_server):
    # adversarial: an approval bound to args A must not dispatch args B
    _fixture_tools_m4()
    env = make_env(tmp_path, mcp_http_server, server_over=MUTATE_SERVER)
    t, box = _call_in_thread(env, "researcher", "mcp_t1__mutate", {"text": "approved"})
    ap = _wait_pending(env.store, "mcp_t1__mutate")
    env.gw.approval_manager.decide(ap["approval_id"], approve=True, operator="cli:alice")
    t.join(15)
    assert box["res"].ok
    consumed = env.store.get_approval(ap["approval_id"])
    assert consumed["status"] == "consumed"
    # direct manager-level attempt with DIFFERENT args under the consumed approval
    import anyio

    async def go():
        sess = await env.mgr.open("t1", run_id=env.run_id, lease_owner="w1",
                                  lease_generation=env.lease)
        try:
            await env.mgr.call_tool(sess, "mutate", {"text": "TAMPERED"},
                                    run_id=env.run_id, lease_owner="w1",
                                    lease_generation=env.lease,
                                    approval_id=ap["approval_id"])
            return "DISPATCHED (BAD)"
        except McpDispatchError:
            return "blocked"
        finally:
            await sess.close()
    assert anyio.run(go) == "blocked"
    assert McpFixtureHandler.tool_calls == 1  # the tampered call never reached the wire
    # store-level: consuming the same approval with a different args hash fails
    assert not env.store.start_execution(
        execution_id="deadbeef" * 4, run_id=env.run_id, agent="researcher",
        tool="mcp_t1__mutate", args_sha256=args_sha256({"text": "TAMPERED"}),
        status="started", approval_id=ap["approval_id"],
        expected_args_sha256=args_sha256({"text": "TAMPERED"}),
        lease_owner="w1", lease_generation=env.lease)


def test_m4_capability_drift_blocks_even_approved_dispatch(tmp_path, mcp_http_server):
    _fixture_tools_m4()
    env = make_env(tmp_path, mcp_http_server, server_over=MUTATE_SERVER)
    t, box = _call_in_thread(env, "researcher", "mcp_t1__mutate", {"text": "x"})
    ap = _wait_pending(env.store, "mcp_t1__mutate")
    env.gw.approval_manager.decide(ap["approval_id"], approve=True, operator="cli:alice")
    # server now reports a DRIFTED schema for the tool -> re-bind fails closed
    McpFixtureHandler.mode = "drift"
    t.join(15)
    assert not t.is_alive()
    McpFixtureHandler.mode = "ok"
    assert not box["res"].ok  # rejected, never dispatched with a stale binding
    assert McpFixtureHandler.tool_calls == 0
    # consumed at ledger start (before the failed dispatch)
    assert env.store.get_approval(ap["approval_id"])["status"] == "consumed"
    led = [r for r in env.store.ledger_list(run_id=env.run_id)
           if r["approval_id"] == ap["approval_id"]]
    assert led and led[0]["status"] in ("failed", "rejected", "unknown")


def test_m4_expired_approval_cannot_dispatch(tmp_path, mcp_http_server):
    _fixture_tools_m4()
    env = make_env(tmp_path, mcp_http_server, server_over=MUTATE_SERVER)
    t, box = _call_in_thread(env, "researcher", "mcp_t1__mutate", {"text": "x"})
    ap = _wait_pending(env.store, "mcp_t1__mutate")
    env.gw.approval_manager.decide(ap["approval_id"], approve=True, operator="cli:alice")
    # crash the clock past the approval expiry while the gateway is waiting
    env.store._m2_clock["now"] += timedelta(seconds=3600)
    t.join(15)
    assert not t.is_alive()
    assert not box["res"].ok
    assert McpFixtureHandler.tool_calls == 0
    assert env.store.get_approval(ap["approval_id"])["status"] in ("expired", "approved")


def test_m4_concurrent_consumption_is_single_use(tmp_path, mcp_http_server):
    # two racing executions sharing ONE approved approval: exactly one wins
    _fixture_tools_m4()
    env = make_env(tmp_path, mcp_http_server, server_over=MUTATE_SERVER)
    t, box = _call_in_thread(env, "researcher", "mcp_t1__mutate", {"text": "race"})
    ap = _wait_pending(env.store, "mcp_t1__mutate")
    env.gw.approval_manager.decide(ap["approval_id"], approve=True, operator="cli:alice")
    t.join(15)
    assert box["res"].ok
    digest = args_sha256({"text": "race"})
    results = []
    lock = threading.Lock()

    def race(i):
        ok = env.store.start_execution(
            execution_id=f"{i:04x}" * 8, run_id=env.run_id, agent="researcher",
            tool="mcp_t1__mutate", tool_version=ap["tool_version"],
            args_sha256=digest, status="started", approval_id=ap["approval_id"],
            expected_args_sha256=digest, lease_owner="w1", lease_generation=env.lease)
        with lock:
            results.append(ok)
    threads = [threading.Thread(target=race, args=(i,)) for i in range(4)]
    for th in threads:
        th.start()
    for th in threads:
        th.join(10)
    assert sum(1 for r in results if r) == 0  # already consumed by the gateway call
    assert McpFixtureHandler.tool_calls == 1  # exactly one real dispatch ever


def test_m4_cross_agent_and_cross_run_substitution_rejected(tmp_path, mcp_http_server):
    _fixture_tools_m4()
    env = make_env(tmp_path, mcp_http_server, server_over=MUTATE_SERVER)
    t, box = _call_in_thread(env, "researcher", "mcp_t1__mutate", {"text": "bind"})
    ap = _wait_pending(env.store, "mcp_t1__mutate")
    env.gw.approval_manager.decide(ap["approval_id"], approve=True, operator="cli:alice")
    t.join(15)
    assert box["res"].ok
    verifier = make_mcp_approval_verifier(env.store)
    base = dict(approval_id=ap["approval_id"], server_id="t1", tool_name="mutate",
                binding_digest=ap["tool_version"], args_sha256=ap["args_sha256"],
                run_id=env.run_id)
    # M5: the genuine binding verifies only while its ledger execution is ACTIVE
    assert verifier(**base) is False  # the lifecycle call already completed
    # construct an active (started) ledger row bound to a consumed approval
    from geosgan_hive.tool_gateway import ToolExecutionContext as TEC
    spec = env.catalog.get("mcp_t1__mutate").spec
    req2 = env.gw.approval_manager.create(
        ctx=TEC(agent="researcher", run_id=env.run_id, task_id="t"), spec=spec,
        args={"text": "bind"}, operation="mcp_tool_call", target="t1/mutate",
        preconditions={"mcp_binding": {
            "server_id": "t1", "tool": "mutate", "binding_digest": ap["tool_version"],
            "protocol_revision": "2025-06-18"}})
    env.gw.approval_manager.decide(req2.approval_id, approve=True, operator="cli:alice")
    assert env.store.consume_approval(req2.approval_id,
                                      expected_args_sha256=req2.args_sha256)
    assert env.store.ledger_start(
        execution_id="ab" * 16, run_id=env.run_id, task_id="t", agent="researcher",
        tool="mcp_t1__mutate", tool_version=ap["tool_version"],
        args_sha256=req2.args_sha256, args_json="{}", status="started",
        approval_id=req2.approval_id, lease_owner="w1", lease_generation=env.lease)
    base2 = dict(approval_id=req2.approval_id, server_id="t1", tool_name="mutate",
                 binding_digest=ap["tool_version"], args_sha256=req2.args_sha256,
                 run_id=env.run_id)
    assert verifier(**base2) is True  # active ledger execution -> verifies
    assert verifier(**{**base, "run_id": "other-run"}) is False
    assert verifier(**{**base, "agent": "mallory"}) is False
    assert verifier(**{**base, "args_sha256": args_sha256({"text": "other"})}) is False
    assert verifier(**{**base, "binding_digest": "0" * 64}) is False
    assert verifier(**{**base, "approval_id": "f" * 32}) is False
    # a pending (not consumed) approval never verifies
    env2 = make_env(tmp_path, mcp_http_server, server_over=MUTATE_SERVER)
    t2, _box2 = _call_in_thread(env2, "researcher", "mcp_t1__mutate", {"text": "p"})
    ap2 = _wait_pending(env2.store, "mcp_t1__mutate")
    v2 = make_mcp_approval_verifier(env2.store)
    assert v2(approval_id=ap2["approval_id"], server_id="t1", tool_name="mutate",
              binding_digest=ap2["tool_version"], args_sha256=ap2["args_sha256"],
              run_id=env2.run_id) is False  # still pending
    env2.gw.approval_manager.decide(ap2["approval_id"], approve=False, operator="cli:bob")
    t2.join(10)
    # unauthorized agent never reaches the approval stage at all
    res = env.call("intern", "mcp_t1__mutate", {"text": "x"})
    assert not res.ok and "not allowed" in res.error


def test_m4_lease_loss_blocks_approved_dispatch(tmp_path, mcp_http_server):
    _fixture_tools_m4()
    env = make_env(tmp_path, mcp_http_server, server_over=MUTATE_SERVER)
    t, box = _call_in_thread(env, "researcher", "mcp_t1__mutate", {"text": "lease"})
    ap = _wait_pending(env.store, "mcp_t1__mutate")
    env.gw.approval_manager.decide(ap["approval_id"], approve=True, operator="cli:alice")
    # lease expires while the gateway is between approval and consumption
    env.store._m2_clock["now"] += timedelta(seconds=3600)
    t.join(15)
    assert not t.is_alive()
    assert not box["res"].ok  # lease revalidation failed -> fail closed
    assert McpFixtureHandler.tool_calls == 0


def test_m4_denied_cost_and_forbidden_never_dispatchable(tmp_path, mcp_http_server):
    # paid / unknown cost -> DENIED at registration (never registered) and at
    # the manager even with a forged approval id; approval cannot override DENIED
    _fixture_tools("paid_tool", "mystery", "wipe")
    env = make_env(tmp_path, mcp_http_server, server_over={"tools": [
        {"name": "echo", "side_effect": "read_only"},
        {"name": "paid_tool", "side_effect": "external_mutation",
         "cost_class": "paid"},
        {"name": "mystery", "side_effect": "local_mutation", "cost_class": "unknown"},
        {"name": "wipe", "side_effect": "forbidden"},
    ]})
    assert env.registered == ["mcp_t1__echo"]
    assert sorted(env.skipped) == ["mcp_t1__mystery", "mcp_t1__paid_tool", "mcp_t1__wipe"]
    for tool in ("mcp_t1__paid_tool", "mcp_t1__mystery", "mcp_t1__wipe"):
        res = env.call("researcher", tool, {})
        assert not res.ok and "unknown tool" in res.error
    # manager-level: even with an approval id, DENIED tools stay blocked
    import anyio

    async def go():
        sess = await env.mgr.open("t1", run_id=env.run_id, lease_owner="w1",
                                  lease_generation=env.lease)
        try:
            await env.mgr.call_tool(sess, "paid_tool", {}, run_id=env.run_id,
                                    lease_owner="w1", lease_generation=env.lease,
                                    approval_id="f" * 32)
            return "DISPATCHED (BAD)"
        except McpDispatchError:
            return "blocked"
        finally:
            await sess.close()
    assert anyio.run(go) == "blocked"
    assert McpFixtureHandler.tool_calls == 0


def test_m4_production_bypass_attempts_fail_closed(tmp_path, mcp_http_server):
    # (a) no verifier wired -> approval-gated dispatch always blocked
    _fixture_tools_m4()
    env = make_env(tmp_path, mcp_http_server, server_over=MUTATE_SERVER,
                   with_verifier=False)
    assert env.mgr._approval_verifier is None
    t, box = _call_in_thread(env, "researcher", "mcp_t1__mutate", {"text": "x"})
    ap = _wait_pending(env.store, "mcp_t1__mutate")
    env.gw.approval_manager.decide(ap["approval_id"], approve=True, operator="cli:alice")
    t.join(15)
    assert not box["res"].ok  # manager refused: no verifier -> fail closed
    assert McpFixtureHandler.tool_calls == 0
    # (b) production kill switches: discovery itself blocked (M3 regression)
    from geosgan_hive import McpDispatchError as _MDE
    from geosgan_hive import register_mcp_tools
    from geosgan_hive.tool_registry import ToolCatalog
    reg = make_registry(http_server_cfg())
    mgr, store, run_id, lease = make_manager(tmp_path, reg, port=mcp_http_server,
                                             allow_remote=False)
    with pytest.raises(_MDE, match="BLOCKED"):
        register_mcp_tools(ToolCatalog(), mgr, reg, lease_lookup=store.get,
                           run_id=run_id, lease_owner="w1", lease_generation=lease)


# ---- D: crash recovery / uncertain effects -------------------------------------------

def test_m4_crash_points_and_no_auto_replay(tmp_path, mcp_http_server):
    _fixture_tools_m4()
    env = make_env(tmp_path, mcp_http_server, server_over=MUTATE_SERVER)
    # crash point 1: before approval — nothing exists
    assert env.store.list_approvals() == []
    assert env.store.ledger_list(run_id=env.run_id) == []
    # crash point 2: approved but never consumed (gateway "crashed" before
    # ledger start) — the approval stays approved; consumption is single-use and
    # bound; a later operator resolution must not auto-repeat anything
    t, box = _call_in_thread(env, "researcher", "mcp_t1__mutate", {"text": "once"})
    ap = _wait_pending(env.store, "mcp_t1__mutate")
    env.gw.approval_manager.decide(ap["approval_id"], approve=True, operator="cli:alice")
    t.join(15)
    assert box["res"].ok
    calls_after_first = McpFixtureHandler.tool_calls
    assert calls_after_first == 1
    # replaying the SAME execution id is refused (no double dispatch)
    assert not env.store.ledger_start(
        execution_id=box["res"].execution_id, run_id=env.run_id, agent="researcher",
        tool="mcp_t1__mutate", tool_version=ap["tool_version"],
        args_sha256=ap["args_sha256"], args_json="{}", status="reserved")
    # the approval is consumed — a second consumption attempt fails
    assert not env.store.consume_approval(ap["approval_id"],
                                          expected_args_sha256=ap["args_sha256"])
    # crash point 3: a NEW call needs a NEW approval (operator resolution never
    # silently reuses/repeats the old one)
    t2, box2 = _call_in_thread(env, "researcher", "mcp_t1__mutate", {"text": "once"})
    ap2 = _wait_pending(env.store, "mcp_t1__mutate")
    assert ap2["approval_id"] != ap["approval_id"]
    env.gw.approval_manager.decide(ap2["approval_id"], approve=False, operator="cli:alice")
    t2.join(10)
    assert not box2["res"].ok
    assert McpFixtureHandler.tool_calls == 1  # denied -> still no dispatch


def test_m4_timeout_during_mutation_marks_unknown_never_replays(tmp_path, mcp_http_server):
    # crash point 4/5: the simulated effect happens at the fixture but the
    # gateway times out before completion persistence -> ledger "unknown",
    # and NOTHING automatically replays the mutation
    _fixture_tools_m4()
    # re-register with a tiny op timeout so the slow fixture times out
    from geosgan_hive import register_mcp_tools
    from geosgan_hive.tool_registry import ToolCatalog
    reg = make_registry(http_server_cfg(**MUTATE_SERVER))
    mgr, store, run_id, lease = make_manager(tmp_path, reg, port=mcp_http_server)
    mgr._approval_verifier = make_mcp_approval_verifier(store)
    from geosgan_hive import make_mcp_dispatch_marker
    mgr._dispatch_marker = make_mcp_dispatch_marker(store)
    catalog = ToolCatalog()
    registered, _ = register_mcp_tools(catalog, mgr, reg, lease_lookup=store.get,
                                       run_id=run_id, lease_owner="w1",
                                       lease_generation=lease, op_timeout_seconds=1.0)
    from geosgan_hive.approvals import ApprovalManager
    from geosgan_hive.collaboration import CollaborationPolicy
    from geosgan_hive.run_context import RunContext
    from geosgan_hive.tool_gateway import ToolExecutionContext, ToolGateway
    from geosgan_hive.tool_policy import build_policy
    policy = build_policy(global_enabled=registered,
                          agent_permissions={"researcher": (True, registered)})
    gw = ToolGateway(catalog, policy, store=store, approval_manager=ApprovalManager(store),
                     strict=True)
    rc = RunContext(run_id, CollaborationPolicy(), lease_owner="w1", lease_generation=lease)

    def call():
        return gw.execute("mcp_t1__mutate", {"text": "slow"},
                          ctx=ToolExecutionContext(agent="researcher", run_id=run_id,
                                                   task_id="t"),
                          run_context=rc)
    McpFixtureHandler.mode = "slow_short"  # fixture sleeps 1.2s > 1.0s timeout
    box: dict = {}
    t = threading.Thread(target=lambda: box.setdefault("res", call()), daemon=True)
    t.start()
    ap = _wait_pending(store, "mcp_t1__mutate")
    ApprovalManager(store).decide(ap["approval_id"], approve=True, operator="cli:alice")
    t.join(20)
    McpFixtureHandler.mode = "ok"
    assert not t.is_alive()
    res = box["res"]
    assert not res.ok and res.status == "timeout"
    # the effect DID happen once at the fixture, but the outcome is uncertain:
    assert McpFixtureHandler.tool_calls == 1
    led = [r for r in store.ledger_list(run_id=run_id)
           if r["execution_id"] == res.execution_id]
    assert led and led[0]["status"] in ("unknown", "failed", "timeout")
    # no automatic replay: a manual retry with the same execution id is refused
    assert not store.ledger_start(
        execution_id=res.execution_id, run_id=run_id, agent="researcher",
        tool="mcp_t1__mutate", tool_version=ap["tool_version"],
        args_sha256=ap["args_sha256"], args_json="{}", status="reserved")
    assert McpFixtureHandler.tool_calls == 1  # still exactly one physical effect


# ---- G: resource efficiency -----------------------------------------------------------

def test_m4_no_sdk_import_or_threads_without_mcp_use(tmp_path):
    # G: the optional SDK stays unimported unless MCP is actually used, and the
    # production gateway never touches it; no lingering non-daemon threads
    # NOTE: do NOT import test_mcp_m2 here — its module-level importorskip
    # would import the SDK and defeat the lazy-import check
    code = """
import sys
sys.path.insert(0, 'src')
import geosgan_hive
from geosgan_hive import HiveConfig
from geosgan_hive.checkpoints import CheckpointStore, PersistMode
from geosgan_hive.tool_factory import build_tool_gateway
import tempfile, pathlib
tmp = pathlib.Path(tempfile.mkdtemp())
store = CheckpointStore(str(tmp / 'db.sqlite'), persist_mode=PersistMode.RESUMABLE)
hive = HiveConfig.model_validate({
    "supervisor": {"name": "s", "description": "s", "system_prompt": "s",
                   "model": "ollama/llama3.2"},
    "agents": [{"name": "r", "description": "r", "system_prompt": "r",
                 "model": "ollama/llama3.2"}],
    "tools": {"enabled": ["calculator"], "workspace_root": str(tmp)},
    "mcp": {"enabled": True, "servers": []},
})
gw = build_tool_gateway(hive, store=store)
assert 'mcp' not in sys.modules, "SDK imported although no MCP tool was used"
print('M4_LAZY_OK')
"""
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         cwd=str(Path(__file__).resolve().parents[1]))
    assert "M4_LAZY_OK" in out.stdout, out.stderr[-500:]


def test_m4_no_lingering_threads_after_gateway_call(tmp_path, mcp_http_server):
    env = make_env(tmp_path, mcp_http_server)
    before = {th.name for th in threading.enumerate()}
    res = env.call("researcher", "mcp_t1__echo", {"text": "threads"})
    assert res.ok
    time.sleep(0.2)  # let any watcher threads finish
    after = {th.name for th in threading.enumerate()}
    new = [n for n in after - before if not n.startswith("tool-")]
    assert not new, f"lingering non-tool threads: {new}"
