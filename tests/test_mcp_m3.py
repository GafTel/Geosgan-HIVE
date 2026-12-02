"""M3 (v0.9.0): secure MCP Tool Gateway integration — offline tests only.

Reuses the M2 loopback fixtures (imported from test_mcp_m2). Covers: adapter
registration (namespaces, skips, collisions), gateway end-to-end read-only call
with durable ledger, per-agent least privilege, unknown/forbidden/approval-
required tools denied, sanitized errors (no secret leakage), oversized output,
capability substitution, budget exhaustion, lease expiry, timeout, duplicate
execution ids, production catalog/manager blocks, missing mcp extra, and a
supervisor-driven FakeLLM agent integration through the real ToolGateway.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("mcp", reason="optional mcp extra not installed")

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_mcp_m2 import (  # noqa: E402
    ECHO_SCHEMA,
    ECHO_TOOL,
    McpFixtureHandler,
    http_server_cfg,
    make_apis_dict,
    make_manager,
    make_registry,
)
from test_mcp_m2 import mcp_http_server as _http_fixture  # noqa: E402,F401


@pytest.fixture
def mcp_http_server(_http_fixture):  # noqa: F811
    return _http_fixture

from geosgan_hive import (  # noqa: E402
    UNTRUSTED_MCP_OUTPUT,
    HiveConfig,
    McpDispatchError,
    register_mcp_tools,
)
from geosgan_hive.approvals import ApprovalManager  # noqa: E402
from geosgan_hive.collaboration import CollaborationPolicy  # noqa: E402
from geosgan_hive.errors import ToolValidationError  # noqa: E402
from geosgan_hive.run_context import RunContext  # noqa: E402
from geosgan_hive.tool_factory import build_tool_gateway  # noqa: E402
from geosgan_hive.tool_gateway import (  # noqa: E402
    BuiltinToolAdapter,  # noqa: E402
    ToolExecutionContext,
    ToolGateway,
)
from geosgan_hive.tool_policy import build_policy  # noqa: E402
from geosgan_hive.tool_registry import ToolCatalog  # noqa: E402
from geosgan_hive.tool_spec import SideEffect, ToolSpec  # noqa: E402
from geosgan_hive.tools import CalculatorTool  # noqa: E402


def _tool(name):
    return {"name": name, "description": "untrusted fixture tool",
            "inputSchema": {"type": "object", "additionalProperties": False}}


def _fixture_tools(*names):
    """Make the loopback fixture report these tools (plus echo)."""
    McpFixtureHandler.tools = [ECHO_TOOL] + [_tool(n) for n in names]


def make_env(tmp_path, port, server_over=None, per_run_requests=50, limit_over=None,
             with_native=False, approval_expiry=600.0, with_verifier=True):
    """Registry + fixture-flagged manager + ToolGateway wired to a durable store."""
    reg = make_registry(http_server_cfg(**(server_over or {})))
    mgr, store, run_id, lease = make_manager(tmp_path, reg, port=port,
                                             per_run_requests=per_run_requests,
                                             limit_over=limit_over)
    if with_verifier:
        # M4/M6-A: wire the durable-approval verifier + single-dispatch marker
        from geosgan_hive import make_mcp_approval_verifier, make_mcp_dispatch_marker
        mgr._approval_verifier = make_mcp_approval_verifier(store)
        mgr._dispatch_marker = make_mcp_dispatch_marker(store)
    catalog = ToolCatalog()
    if with_native:
        t = CalculatorTool()
        spec = ToolSpec(name=t.name, description=t.description, input_model=None)
        catalog.register(spec, BuiltinToolAdapter(t, spec))
    registered, skipped = register_mcp_tools(
        catalog, mgr, reg, lease_lookup=store.get,
        run_id=run_id, lease_owner="w1", lease_generation=lease)
    policy = build_policy(
        global_enabled=registered + (["calculator"] if with_native else []),
        agent_permissions={
            "researcher": (True, registered + (["calculator"] if with_native else [])),
            "intern": (True, []),
        })
    gw = ToolGateway(catalog, policy, store=store,
                     approval_manager=ApprovalManager(store, expiry_seconds=approval_expiry),
                     strict=True)
    rc = RunContext(run_id, CollaborationPolicy(), lease_owner="w1", lease_generation=lease)

    def call(agent, tool, args):
        return gw.execute(tool, args,
                          ctx=ToolExecutionContext(agent=agent, run_id=run_id, task_id="t"),
                          run_context=rc)
    return SimpleNamespace(reg=reg, mgr=mgr, store=store, catalog=catalog, gw=gw, rc=rc,
                           run_id=run_id, lease=lease, registered=registered,
                           skipped=skipped, call=call)


# ---- registration ----------------------------------------------------------------------

def test_m3_registration_namespace_and_skips(tmp_path, mcp_http_server):
    _fixture_tools("wipe", "mutate")
    env = make_env(tmp_path, mcp_http_server,
                   server_over={"tools": [
                       {"name": "echo", "side_effect": "read_only"},
                       {"name": "wipe", "side_effect": "forbidden"},
                       {"name": "mutate", "side_effect": "local_mutation",
                        "requires_approval": True},
                   ]})
    # M4: approval-required (mutating) tools are now REGISTERED with
    # requires_approval=True (durable approval lifecycle); only DENIED tools
    # (forbidden) are skipped
    assert env.registered == ["mcp_t1__echo", "mcp_t1__mutate"]
    assert env.skipped == ["mcp_t1__wipe"]
    assert not any(n.startswith("mcp_") and n not in env.registered
                   for n in env.catalog.names())
    spec = env.catalog.get("mcp_t1__echo").spec
    assert spec.category == "mcp"
    assert spec.side_effect is SideEffect.READ_ONLY
    assert spec.approval_required is False
    assert len(spec.version) == 64  # binding digest as tool version
    mut = env.catalog.get("mcp_t1__mutate").spec
    assert mut.approval_required is True
    assert mut.side_effect is SideEffect.LOCAL_MUTATION
    # server description never propagated (untrusted); operator text only
    assert "fixture tool" not in spec.description


def test_m3_namespace_collision_aborts_registration(tmp_path, mcp_http_server):
    reg = make_registry(http_server_cfg())
    mgr, store, run_id, lease = make_manager(tmp_path, reg, port=mcp_http_server)
    catalog = ToolCatalog()
    t = CalculatorTool()
    # a "native" tool already squatting on the deterministic MCP namespace
    clash = ToolSpec(name="mcp_t1__echo", description="native squatter", input_model=None)
    catalog.register(clash, BuiltinToolAdapter(t, clash))
    with pytest.raises(ToolValidationError, match="collides"):
        register_mcp_tools(catalog, mgr, reg, lease_lookup=store.get,
                           run_id=run_id, lease_owner="w1", lease_generation=lease)
    assert catalog.names() == ["mcp_t1__echo"]  # unchanged: only the squatter
    assert catalog.get("mcp_t1__echo").spec.description == "native squatter"


def test_m3_missing_mcp_extra_fails_closed(tmp_path, mcp_http_server):
    tests_dir = str(Path(__file__).resolve().parent)
    code = f"""
import sys
sys.path.insert(0, {tests_dir!r})
from test_mcp_m2 import make_registry, http_server_cfg, make_manager
sys.modules['mcp'] = None  # block the SDK only AFTER the test helpers imported
import tempfile, pathlib
from geosgan_hive import register_mcp_tools, McpUnavailableError
from geosgan_hive.tool_registry import ToolCatalog
tmp = pathlib.Path(tempfile.mkdtemp())
reg = make_registry(http_server_cfg())
mgr, store, run_id, lease = make_manager(tmp, reg, port=1)
cat = ToolCatalog()
try:
    register_mcp_tools(cat, mgr, reg, lease_lookup=store.get,
                       run_id=run_id, lease_owner='w1', lease_generation=lease)
    raise SystemExit('should have failed closed')
except McpUnavailableError:
    pass
assert cat.names() == []
print('M3_NO_MCP_OK')
"""
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         cwd=str(Path(__file__).resolve().parents[1]))
    assert "M3_NO_MCP_OK" in out.stdout, out.stderr[-500:]


def test_m3_production_manager_blocks_registration_and_dispatch(tmp_path, mcp_http_server):
    # default manager (kill switches ON): discovery itself fails closed,
    # nothing is registered, nothing reaches the wire
    reg = make_registry(http_server_cfg())
    mgr, store, run_id, lease = make_manager(tmp_path, reg, port=mcp_http_server,
                                             allow_remote=False)
    catalog = ToolCatalog()
    with pytest.raises(McpDispatchError, match="BLOCKED"):
        register_mcp_tools(catalog, mgr, reg, lease_lookup=store.get,
                           run_id=run_id, lease_owner="w1", lease_generation=lease)
    assert catalog.names() == []
    assert McpFixtureHandler.hits == []


def test_m3_production_catalog_has_no_mcp_tools(tmp_path):
    # even with an enabled mcp block, the PRODUCTION gateway builder registers
    # no MCP tools — they must not become executable through the agent catalog
    from test_mcp_m2 import make_store
    store = make_store(tmp_path)
    hive = HiveConfig.model_validate({
        "supervisor": {"name": "supervisor", "description": "s", "system_prompt": "s",
                       "model": "ollama/llama3.2"},
        "agents": [{"name": "r", "description": "r", "system_prompt": "r",
                    "model": "ollama/llama3.2",
                    "permissions": {"allow_tools": True, "allowed_tools": ["mcp_t1__echo"]}}],
        "tools": {"enabled": ["calculator", "mcp_t1__echo"], "workspace_root": str(tmp_path)},
        "apis": make_apis_dict(),
        "mcp": {"enabled": True, "servers": [http_server_cfg()]},
    })
    gw = build_tool_gateway(hive, store=store)
    # the production catalog contains no MCP tools at all...
    assert not any(n.startswith("mcp_") for n in gw.catalog.names())
    assert gw.catalog.get("mcp_t1__echo") is None
    # ...so even though the (operator-misconfigured) policy names it, the
    # gateway fails closed at catalog lookup: unknown tool, denied
    store.create_run(run_id="r1", owner="w1", task="t", agent="r", model="m")
    gen = store.get("r1").lease_generation
    rc = RunContext("r1", CollaborationPolicy(), lease_owner="w1", lease_generation=gen)
    res = gw.execute("mcp_t1__echo", {"text": "x"},
                     ctx=ToolExecutionContext(agent="r", run_id="r1", task_id="t"),
                     run_context=rc)
    assert not res.ok and "unknown tool" in res.error


# ---- gateway execution -------------------------------------------------------------------

def test_m3_gateway_read_only_call_with_ledger(tmp_path, mcp_http_server):
    env = make_env(tmp_path, mcp_http_server)
    res = env.call("researcher", "mcp_t1__echo", {"text": "hello"})
    assert res.ok and res.status == "completed"
    assert "echo:hello" in res.output
    assert UNTRUSTED_MCP_OUTPUT in res.output
    assert res.execution_id
    # durable execution ledger row exists for this exact execution id
    rows = env.store.ledger_list(run_id=env.run_id)
    row = next(r for r in rows if r["execution_id"] == res.execution_id)
    assert row["tool"] == "mcp_t1__echo"
    assert len(row["tool_version"]) == 64  # capability binding digest
    # audit event recorded on the run context
    tool_events = [e for e in env.rc.events()
                   if getattr(e, "metadata", {}).get("tool") == "mcp_t1__echo"]
    assert tool_events, "gateway audit event missing for MCP tool"


def test_m3_unauthorized_agent_denied(tmp_path, mcp_http_server):
    env = make_env(tmp_path, mcp_http_server)
    res = env.call("intern", "mcp_t1__echo", {"text": "x"})
    assert not res.ok and res.status == "rejected"
    assert "not allowed" in res.error


def test_m3_unknown_and_forbidden_tools_denied(tmp_path, mcp_http_server):
    env = make_env(tmp_path, mcp_http_server)
    res = env.call("researcher", "mcp_t1__nope", {"text": "x"})
    assert not res.ok and "unknown tool" in res.error
    # forbidden tool was never registered -> same fail-closed path
    env2 = make_env(tmp_path, mcp_http_server,
                    server_over={"tools": [{"name": "echo", "side_effect": "forbidden"}]})
    assert env2.registered == [] and env2.skipped == ["mcp_t1__echo"]
    res2 = env2.call("researcher", "mcp_t1__echo", {"text": "x"})
    assert not res2.ok and "unknown tool" in res2.error


def test_m3_approval_required_suspended_without_dispatch_until_decided(
        tmp_path, mcp_http_server):
    # M4: a mutating MCP tool registers with requires_approval=True; calling it
    # creates a PENDING approval and SUSPENDS without any dispatch; the operator
    # denial rejects the call — no dispatch, no ledger row, approval not consumed.
    import threading
    import time

    _fixture_tools("mutate")
    env = make_env(tmp_path, mcp_http_server, approval_expiry=600.0,
                   server_over={"tools": [
                       {"name": "echo", "side_effect": "read_only"},
                       {"name": "mutate", "side_effect": "local_mutation"},
                   ]})
    assert "mcp_t1__mutate" in env.registered and env.skipped == []
    hits_before = len(McpFixtureHandler.hits)
    box: dict = {}
    t = threading.Thread(
        target=lambda: box.setdefault("res", env.call("researcher", "mcp_t1__mutate",
                                                      {"x": 1})),
        daemon=True)
    t.start()
    pending = []
    for _ in range(100):
        pending = env.store.list_approvals(status="pending")
        if pending:
            break
        time.sleep(0.05)
    assert pending and pending[0]["tool"] == "mcp_t1__mutate"
    # suspended: the adapter opens a session only at dispatch, so the fixture
    # saw NO new request while waiting for the operator
    assert len(McpFixtureHandler.hits) == hits_before
    env.gw.approval_manager.decide(pending[0]["approval_id"], approve=False,
                                   operator="cli:alice")
    t.join(10)
    assert not t.is_alive()
    res = box["res"]
    assert not res.ok and res.status == "rejected"
    assert len(McpFixtureHandler.hits) == hits_before  # still no dispatch
    assert env.store.ledger_list(run_id=env.run_id) == []  # no ledger row
    row = env.store.get_approval(pending[0]["approval_id"])
    assert row["status"] == "denied"  # decided, never consumed


def test_m3_invalid_args_rejected_without_secret_leak(tmp_path, mcp_http_server):
    env = make_env(tmp_path, mcp_http_server)
    secret = "sk-live-secret-value-987654321"
    res = env.call("researcher", "mcp_t1__echo",
                   {"text": 5, "leak": secret})  # wrong type + extra key + secret value
    assert not res.ok and res.status == "rejected"
    assert "authorized schema" in res.error
    assert secret not in res.error
    assert secret not in json.dumps(res.__dict__)
    # nothing sensitive in the durable ledger payload either
    for row in env.store.ledger_list(run_id=env.run_id):
        assert secret not in (row.get("args_json") or "")
    # and not in the run-context audit events
    for e in env.rc.events():
        assert secret not in json.dumps(getattr(e, "metadata", {}), default=str)


def test_m3_oversized_output_bounded(tmp_path, mcp_http_server):
    McpFixtureHandler.mode = "huge"  # 2 MiB result body
    # (a) default binding cap (100_000B): the MCP layer fails closed, returns nothing
    env = make_env(tmp_path, mcp_http_server,
                   server_over={"tools": [{"name": "echo", "side_effect": "read_only"}]},
                   limit_over={"max_wire_bytes": 8 << 20})
    res = env.call("researcher", "mcp_t1__echo", {"text": "x"})
    assert not res.ok and res.output == "" and "MCP client failure" in res.error
    # (b) binding cap above the body, gateway spec cap below it -> truncated
    env2 = make_env(tmp_path, mcp_http_server,
                    server_over={"tools": [{"name": "echo", "side_effect": "read_only",
                                            "max_output_bytes": 3 << 20}]},
                    limit_over={"max_wire_bytes": 8 << 20})
    env2.catalog.get("mcp_t1__echo").spec.max_output_bytes = 500
    res2 = env2.call("researcher", "mcp_t1__echo", {"text": "x"})
    assert res2.ok and res2.truncated and res2.output_bytes <= 500 + 64
    assert "truncated" in res2.output
    McpFixtureHandler.mode = "ok"


def test_m3_capability_substitution_fails_closed(tmp_path, mcp_http_server):
    from geosgan_hive.mcp_contracts import validate_input_schema
    McpFixtureHandler.mode = "list_changed"  # tools drift after the first call
    env = make_env(tmp_path, mcp_http_server,
                   server_over={"tools": [{"name": "echo", "side_effect": "read_only",
                                           "input_schema_sha256":
                                               validate_input_schema(ECHO_SCHEMA)}]})
    r1 = env.call("researcher", "mcp_t1__echo", {"text": "a"})
    assert r1.ok  # first call fine
    # second call opens a fresh session; tools/list now drifted -> bind fails
    # closed (pinned schema mismatch), the tool never executes substituted
    r2 = env.call("researcher", "mcp_t1__echo", {"text": "b"})
    assert not r2.ok and "capability binding failure" in r2.error
    McpFixtureHandler.mode = "ok"


def test_m3_durable_budget_exhaustion_blocks_call(tmp_path, mcp_http_server):
    env = make_env(tmp_path, mcp_http_server)
    # swap in a manager whose durable per-run budget is already exhausted for
    # run-1 (registration consumed 3 requests; limit 3 -> the next is denied)
    reg = env.reg
    mgr_low, _store, _run, _lease = make_manager(tmp_path, reg, port=mcp_http_server,
                                                  per_run_requests=3)
    for name in env.registered:
        env.catalog.get(name).adapter._manager = mgr_low
    res = env.call("researcher", "mcp_t1__echo", {"text": "x"})
    assert not res.ok and res.status == "rejected"


def test_m3_tool_budget_exhaustion_blocks_call(tmp_path, mcp_http_server):
    from geosgan_hive.tool_spec import ToolBudgets
    env = make_env(tmp_path, mcp_http_server)
    env.rc.tool_budgets = ToolBudgets(max_tool_calls_per_run=1)
    r1 = env.call("researcher", "mcp_t1__echo", {"text": "one"})
    assert r1.ok
    r2 = env.call("researcher", "mcp_t1__echo", {"text": "two"})
    assert not r2.ok and "limit per run" in r2.error


def test_m3_lease_expiry_blocks_call(tmp_path, mcp_http_server):
    from datetime import timedelta

    from test_mcp_m2 import NOW
    env = make_env(tmp_path, mcp_http_server)
    r1 = env.call("researcher", "mcp_t1__echo", {"text": "one"})
    assert r1.ok
    env.store._m2_clock["now"] = NOW + timedelta(seconds=120)  # lease TTL expired
    r2 = env.call("researcher", "mcp_t1__echo", {"text": "two"})
    assert not r2.ok and r2.status == "rejected"


def test_m3_timeout_marks_outcome(tmp_path, mcp_http_server):
    McpFixtureHandler.mode = "slow"  # tools/call sleeps 5s
    reg = make_registry(http_server_cfg())
    from test_mcp_m2 import make_manager
    mgr, store, run_id, lease = make_manager(tmp_path, reg, port=mcp_http_server)
    catalog = ToolCatalog()
    register_mcp_tools(catalog, mgr, reg, lease_lookup=store.get,
                       run_id=run_id, lease_owner="w1", lease_generation=lease,
                       op_timeout_seconds=2.0)
    policy = build_policy(global_enabled=["mcp_t1__echo"],
                          agent_permissions={"researcher": (True, ["mcp_t1__echo"])})
    gw = ToolGateway(catalog, policy, store=store, approval_manager=ApprovalManager(store),
                     strict=True)
    rc = RunContext(run_id, CollaborationPolicy(), lease_owner="w1", lease_generation=lease)
    res = gw.execute("mcp_t1__echo", {"text": "x"},
                     ctx=ToolExecutionContext(agent="researcher", run_id=run_id, task_id="t"),
                     run_context=rc)
    assert res.status == "timeout" and not res.ok
    McpFixtureHandler.mode = "ok"


def test_m3_duplicate_execution_id_rejected(tmp_path, mcp_http_server):
    env = make_env(tmp_path, mcp_http_server)
    r1 = env.call("researcher", "mcp_t1__echo", {"text": "one"})
    r2 = env.call("researcher", "mcp_t1__echo", {"text": "two"})
    assert r1.execution_id != r2.execution_id  # unique per call
    # replaying an old execution id is refused by the durable ledger
    ok = env.store.ledger_start(
        execution_id=r1.execution_id, run_id=env.run_id, task_id="t", agent="researcher",
        tool="mcp_t1__echo", tool_version="1", args_sha256="00" * 32, args_json="",
        status="reserved", lease_owner="w1", lease_generation=env.lease)
    assert ok is False


# ---- agent integration (FakeLLM through the real ToolGateway + orchestrator) ------------

def _m3_team_config(tmp_path, db):
    return HiveConfig.model_validate({
        "supervisor": {"name": "supervisor", "description": "s", "system_prompt": "s",
                       "model": "ollama/llama3.2", "max_steps": 10,
                       "permissions": {"allow_tools": False, "allow_delegation": True,
                                       "allowed_agents": ["researcher", "intern"]}},
        "agents": [
            {"name": "researcher", "description": "r", "system_prompt": "r",
             "model": "ollama/llama3.2",
             "permissions": {"allow_tools": True, "allowed_tools": ["mcp_t1__echo"],
                             "allow_delegation": False, "allowed_agents": []},
             "limits": {"max_tool_steps": 5, "max_calls_per_run": 20,
                        "timeout_seconds": 60}},
            {"name": "intern", "description": "i", "system_prompt": "i",
             "model": "ollama/llama3.2",
             "permissions": {"allow_tools": True, "allowed_tools": ["calculator"],
                             "allow_delegation": False, "allowed_agents": []},
             "limits": {"max_tool_steps": 5, "max_calls_per_run": 20,
                        "timeout_seconds": 60}},
        ],
        "checkpoint": {"path": str(db), "persist_mode": "metadata_only"},
        "tools": {"enabled": ["calculator", "mcp_t1__echo"],
                  "workspace_root": str(tmp_path / "ws"), "allow_write": False,
                  "approval": {"expiry_seconds": 600}},
        "apis": make_apis_dict(),
        "mcp": {"enabled": True, "servers": [http_server_cfg()]},
    })


def test_m3_supervisor_driven_agent_integration(tmp_path, mcp_http_server):
    """FakeLLM-driven orchestration: researcher discovers ONLY its authorized MCP
    tool, calls it through the ToolGateway, gets bounded untrusted output; intern
    is denied the same tool; nobody can activate external MCP connections."""

    from test_mcp_m2 import NOW, make_manager, make_registry

    from geosgan_hive.checkpoints import CheckpointStore, PersistMode
    from geosgan_hive.factory import build_team
    from geosgan_hive.gateway import ModelGateway
    from geosgan_hive.llm import FakeLLM
    from geosgan_hive.usage import UsageTracker

    (tmp_path / "ws").mkdir()
    store = CheckpointStore(str(tmp_path / "cp.db"), persist_mode=PersistMode.RESUMABLE,
                            utcnow=lambda: NOW)
    cfg = _m3_team_config(tmp_path, tmp_path / "cp.db")
    gateway = ModelGateway(tracker=UsageTracker())
    supervisor, agents = build_team(cfg, gateway, UsageTracker(), checkpoint_store=store)

    # register the offline fixture MCP tools into the team's shared gateway
    reg = make_registry(http_server_cfg())
    # the MCP manager owns its lease store; the adapter's lease_lookup must be the
    # SAME store or lease fencing (correctly) rejects the identity mismatch
    mgr, mstore, disc_run, disc_lease = make_manager(tmp_path, reg, port=mcp_http_server)
    team_gw = agents["researcher"].tool_gateway
    assert team_gw is agents["intern"].tool_gateway  # one shared gateway
    registered, skipped = register_mcp_tools(
        team_gw.catalog, mgr, reg, lease_lookup=mstore.get,
        run_id=disc_run, lease_owner="w1", lease_generation=disc_lease)
    assert registered == ["mcp_t1__echo"]

    # the prompt of each agent must list only its authorized tools
    researcher_schemas = {s["name"] for s in team_gw.schemas_for("researcher")}
    intern_schemas = {s["name"] for s in team_gw.schemas_for("intern")}
    assert "mcp_t1__echo" in researcher_schemas
    assert "mcp_t1__echo" not in intern_schemas

    def tool_results(messages):
        return [m for m in messages if getattr(m, "agent", None) == "tool"]

    state = {"sup_step": 0}

    def supervisor_handler(messages):
        state["sup_step"] += 1
        if state["sup_step"] == 1:
            return json.dumps({"next": "researcher"})
        if state["sup_step"] == 2:
            return json.dumps({"next": "intern"})
        return json.dumps({"next": "FINISH", "answer": "m3 done"})

    def researcher_handler(messages):
        if not tool_results(messages):
            return json.dumps({"tool": "mcp_t1__echo", "args": {"text": "hello-hive"}})
        last = tool_results(messages)[-1].content
        assert "echo:hello-hive" in last
        assert "Untrusted MCP server output" in last
        return "Researcher: the MCP echo tool returned the expected payload."

    def intern_handler(messages):
        trs = tool_results(messages)
        if not trs:
            # unauthorized: not in intern's allowlist -> gateway must deny
            return json.dumps({"tool": "mcp_t1__echo", "args": {"text": "x"}})
        if "not allowed" in trs[-1].content:
            # also try an unknown mcp tool name -> unknown tool, denied
            return json.dumps({"tool": "mcp_t1__unknown", "args": {}})
        assert "unknown tool" in trs[-1].content
        return "Intern: MCP tool access denied as expected."

    supervisor.llm = FakeLLM(handler=supervisor_handler)
    agents["researcher"].llm = FakeLLM(handler=researcher_handler)
    agents["intern"].llm = FakeLLM(handler=intern_handler)

    result = supervisor.run("use the mcp echo tool", run_id="run-1")
    assert result is not None
    # researcher's tool call succeeded through the gateway; intern was denied twice
    # (tool-result messages live in each agent's own conversation log)
    all_msgs = [m for a in agents.values() for call in a.llm.calls for m in call]
    trs = [m for m in all_msgs if getattr(m, "agent", None) == "tool"]
    echo_results = [m for m in trs if "mcp_t1__echo" in m.content and "Result of" in m.content]
    assert any("echo:hello-hive" in m.content for m in echo_results)
    assert any("not allowed" in m.content for m in trs)
    assert any("unknown tool" in m.content for m in trs)
    # every MCP physical request went to the loopback fixture only
    assert all(h.get("path") == "/mcp" for h in McpFixtureHandler.hits)
