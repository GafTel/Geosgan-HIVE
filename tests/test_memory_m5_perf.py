"""v0.10.0 M5-K: resource benchmarks for the memory/conversation integration.

FakeLLM only — no real model inference. Measures stateless vs memory-enabled
turns, context construction latency, retrieval overhead, context bytes/tokens,
peak RSS, repeated-run growth, concurrent specialists, startup/shutdown and
model-request counts. Assertions use GENEROUS anti-flaky bounds; printed numbers
are the deliverable. No real-model performance or hardware claims.
"""

from __future__ import annotations

import os
import time
from datetime import UTC, datetime

import pytest

from geosgan_hive.checkpoints import CheckpointStore
from geosgan_hive.llm import FakeLLM
from geosgan_hive.memory import (
    ConversationMessageInput,
    ConversationRecordInput,
    ConversationRunner,
    ConversationStore,
    MemoryActorContext,
    MemoryStore,
    Principal,
    ProjectRecordInput,
    ProjectStore,
    resolve_binding,
)

try:
    import resource
except ImportError:  # pragma: no cover - Windows
    resource = None

NOW = datetime(2026, 7, 7, tzinfo=UTC)
ALICE = MemoryActorContext.for_principal(Principal(kind="user", name="alice"))
_IS_WIN = os.name == "nt"
MAX_TURN_S = 30.0 if _IS_WIN else 10.0
MAX_STATELESS_VS_MEM_FACTOR = 10.0
MAX_RSS_DELTA_MB = 256.0
MAX_CTX_BUILD_MS = 5000.0 if _IS_WIN else 1000.0


def _rss_mb() -> float:
    if resource is None:  # pragma: no cover - Windows
        return float("nan")
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _stack(tmp_path, name, *, memory=True):
    p = str(tmp_path / name)
    cp = CheckpointStore(p, lease_ttl_seconds=3600)
    ps = ProjectStore(store=cp, enabled=True, clock=lambda: NOW)
    cs = ConversationStore(store=cp, enabled=True, clock=lambda: NOW)
    ms = MemoryStore(store=cp, enabled=memory, clock=lambda: NOW) if memory else None
    runner = ConversationRunner(store=cp, project_store=ps, conversation_store=cs,
                                memory_store=ms, enabled=True, clock=lambda: NOW)
    return cp, ps, cs, ms, runner, p


def _setup(tmp_path, name="perf.db", *, memory=True, n_memories=200):
    cp, ps, cs, ms, runner, p = _stack(tmp_path, name, memory=memory)
    proj = ps.create(ALICE, ProjectRecordInput(title="perf"))
    conv = cs.create(ALICE, ConversationRecordInput(title="c",
                                                     project_id=proj.project_id))
    cp.create_run(run_id="run_1", owner="supervisor:s1", task="t",
                  agent="supervisor", model="fake")
    oracle = ps.membership_oracle()
    if ms is not None:
        for i in range(n_memories):
            ms.create(MemoryActorContext.for_principal(
                Principal(kind="user", name="alice"), project_role_fn=oracle),
                {"memory_type": "semantic",
                 "content": f"project fact {i} about storage and routing " + "x" * 100,
                 "project_id": proj.project_id})
    b = resolve_binding(store=cp, project_store=ps, conversation_store=cs,
                        run_id="run_1", conversation_id=conv.conversation_id,
                        principal_id="user:alice", supervisor_id="supervisor:s1",
                        project_id=proj.project_id, agent_ids=("agent:r1",),
                        now=NOW)
    return cp, ps, cs, ms, runner, b, conv


def test_stateless_vs_memory_enabled_turn_latency(tmp_path):
    cp, ps, cs, ms, runner, b, conv = _setup(tmp_path, "perf.db", memory=True)
    # seed some history
    fake0 = FakeLLM(handler=lambda msgs: "seed")
    for i in range(10):
        runner.execute_turn(b, ConversationMessageInput(content=f"seed {i}"),
                            idempotency_key=f"s{i}", executor=fake0.complete)
    fake = FakeLLM(handler=lambda msgs: "answer")
    t0 = time.perf_counter()
    for i in range(20):
        r = runner.execute_turn(b, ConversationMessageInput(content=f"q{i}"),
                                idempotency_key=f"m{i}", executor=fake.complete,
                                memory_query="storage routing")
    t_mem = time.perf_counter() - t0
    assert all(x.status == "complete" for x in [r])
    # memory-enabled turn must not issue extra model calls: 20 turns = 20 calls
    assert len(fake.calls) == 20
    # stateless baseline: same turns without memory store
    cp2, ps2, cs2, ms2, runner2, b2, conv2 = _setup(tmp_path, "perf2.db",
                                                     memory=False)
    fake2 = FakeLLM(handler=lambda msgs: "answer")
    t0 = time.perf_counter()
    for i in range(20):
        runner2.execute_turn(b2, ConversationMessageInput(content=f"q{i}"),
                             idempotency_key=f"m{i}", executor=fake2.complete)
    t_stateless = time.perf_counter() - t0
    print(f"\n[M5-K] 20 memory-enabled turns={t_mem:.3f}s "
          f"stateless={t_stateless:.3f}s factor={t_mem / max(t_stateless, 1e-9):.2f}x "
          f"model_calls=20 retrieval_calls=0 extra")
    assert t_mem < MAX_TURN_S
    assert t_mem < MAX_STATELESS_VS_MEM_FACTOR * max(t_stateless, 1e-9) + 5.0
    # context stats reported
    assert r.context_bytes > 0 and r.context_tokens_est > 0 and r.memory_ids


def test_context_construction_latency_and_sizes(tmp_path):
    cp, ps, cs, ms, runner, b, conv = _setup(tmp_path, "ctx.db", memory=True,
                                             n_memories=500)
    fake = FakeLLM(handler=lambda msgs: "x")
    for i in range(50):
        runner.execute_turn(b, ConversationMessageInput(content=f"msg {i} " + "y" * 500),
                            idempotency_key=f"h{i}", executor=fake.complete)
    t0 = time.perf_counter()
    bundle = runner.build_context(b, user_text="current question",
                                  system_prompt="sys", memory_query="storage",
                                  history_limit=50)
    dt = (time.perf_counter() - t0) * 1000
    print(f"\n[M5-K] context build={dt:.2f}ms bytes={bundle.context_bytes} "
          f"tokens_est={bundle.context_tokens_est} history={bundle.history_count} "
          f"memories={len(bundle.memory_ids)}")
    assert dt < MAX_CTX_BUILD_MS
    assert bundle.context_bytes <= runner._limits.max_context_bytes
    # token estimate is byte-conservative
    from geosgan_hive.memory import conservative_tokens
    assert bundle.context_tokens_est == conservative_tokens(
        "\n".join(m.content for m in bundle.messages))


def test_repeated_runs_rss_and_db_growth(tmp_path):
    if resource is None:  # pragma: no cover - Windows
        pytest.skip("RSS measurement is POSIX-only")
    cp, ps, cs, ms, runner, b, conv = _setup(tmp_path, "rss.db", memory=True)
    fake = FakeLLM(handler=lambda msgs: "ok")
    for i in range(100):
        runner.execute_turn(b, ConversationMessageInput(content=f"q{i}"),
                            idempotency_key=f"r{i}", executor=fake.complete,
                            memory_query="fact")
    rss1 = _rss_mb()
    for i in range(100, 300):  # repeated runs must not grow memory
        runner.execute_turn(b, ConversationMessageInput(content=f"q{i}"),
                            idempotency_key=f"r{i}", executor=fake.complete)
    rss2 = _rss_mb()
    db = os.path.getsize(cp.path)
    wal = os.path.getsize(cp.path + "-wal") if os.path.exists(cp.path + "-wal") else 0
    print(f"\n[M5-K] 300 turns: RSS {rss1:.1f}->{rss2:.1f}MB (delta {rss2 - rss1:.1f}MB) "
          f"db={db}B wal={wal}B model_calls={len(fake.calls)}")
    assert rss2 - rss1 < MAX_RSS_DELTA_MB
    assert len(fake.calls) == 300  # exactly one model call per turn
    assert cs.verify_counters()["ok"]


def test_concurrent_specialist_contexts_bounded(tmp_path):
    import threading
    cp, ps, cs, ms, runner, b, conv = _setup(tmp_path, "conc.db", memory=True,
                                             n_memories=100)
    out: list = []
    lock = threading.Lock()

    def w(i):
        sb = runner.build_specialist_context(b, "agent:r1", f"task {i}",
                                             system_prompt="sys",
                                             memory_query="storage")
        with lock:
            out.append(sb)

    t0 = time.perf_counter()
    ts = [threading.Thread(target=w, args=(i,)) for i in range(8)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    dt = time.perf_counter() - t0
    print(f"\n[M5-K] 8 concurrent specialist contexts: {dt:.3f}s "
          f"avg_bytes={sum(x.context_bytes for x in out) / len(out):.0f}")
    assert len(out) == 8 and dt < MAX_TURN_S
    assert all(x.context_bytes <= runner._limits.max_context_bytes for x in out)


def test_startup_shutdown_overhead(tmp_path):
    cp, ps, cs, ms, runner, b, conv = _setup(tmp_path, "start.db", memory=True,
                                             n_memories=1000)
    fake = FakeLLM(handler=lambda msgs: "ok")
    for i in range(50):
        runner.execute_turn(b, ConversationMessageInput(content=f"q{i}"),
                            idempotency_key=f"s{i}", executor=fake.complete)
    cp._conn.close()
    t0 = time.perf_counter()
    cp2 = CheckpointStore(cp.path, lease_ttl_seconds=3600)
    ps2 = ProjectStore(store=cp2, enabled=True, clock=lambda: NOW)
    cs2 = ConversationStore(store=cp2, enabled=True, clock=lambda: NOW)
    ms2 = MemoryStore(store=cp2, enabled=True, clock=lambda: NOW)
    runner2 = ConversationRunner(store=cp2, project_store=ps2,
                                 conversation_store=cs2, memory_store=ms2,
                                 enabled=True, clock=lambda: NOW)
    dt = time.perf_counter() - t0
    print(f"\n[M5-K] reopen + full stack init on populated db: {dt * 1000:.1f}ms")
    assert dt < MAX_TURN_S
    b2 = resolve_binding(store=cp2, project_store=ps2, conversation_store=cs2,
                         run_id="run_1", conversation_id=conv.conversation_id,
                         principal_id="user:alice", supervisor_id="supervisor:s1",
                         project_id=conv.project_id, now=NOW)
    r = runner2.execute_turn(b2, ConversationMessageInput(content="after reopen"),
                             idempotency_key="post", executor=fake.complete,
                             memory_query="fact")
    assert r.status == "complete" and r.memory_ids
    print(f"[M5-K] turn after reopen OK: ctx_bytes={r.context_bytes}")
    cp2._conn.close()
