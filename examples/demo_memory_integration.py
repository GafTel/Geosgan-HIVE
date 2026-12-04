"""v0.10.0 M5 offline demo: persistent projects, conversations and memory with
a FakeLLM supervisor turn — fully offline, zero cost, synthetic content only.

Shows (M5-L):
1. create a project + conversation, store explicitly authorized project memory;
2. execute a FakeLLM conversation turn (user message persisted, bounded context
   with authorized memory, assistant reply persisted);
3. close the runtime, REOPEN the same local database, continue the conversation
   using relevant authorized history + memory;
4. specialist context sharing (least privilege);
5. isolation from a second project;
6. usage/context/memory diagnostics without exposing secrets.

No network, no paid services, no real model inference. Run:
    python examples/demo_memory_integration.py
"""

from __future__ import annotations

import os
import tempfile
from datetime import UTC, datetime

from geosgan_hive.checkpoints import CheckpointStore
from geosgan_hive.llm import FakeLLM
from geosgan_hive.memory import (
    ConversationMessageInput,
    ConversationRecordInput,
    ConversationRunner,
    ConversationStore,
    HistoryQuery,
    MemoryActorContext,
    MemoryStore,
    Principal,
    ProjectRecordInput,
    ProjectRole,
    ProjectStore,
    resolve_binding,
)

NOW = datetime(2026, 7, 7, tzinfo=UTC)
ALICE = MemoryActorContext.for_principal(Principal(kind="user", name="alice"))
BOB = MemoryActorContext.for_principal(Principal(kind="user", name="bob"))
SUP = "supervisor:s1"


def banner(t: str) -> None:
    print(f"\n=== {t} ===")


def main() -> None:
    tmp = tempfile.mkdtemp(prefix="hive-m5-demo-")
    db = os.path.join(tmp, "hive.db")
    print(f"demo database: {db}")

    def open_stack():
        cp = CheckpointStore(db, lease_ttl_seconds=3600)
        ps = ProjectStore(store=cp, enabled=True, clock=lambda: NOW)
        cs = ConversationStore(store=cp, enabled=True, clock=lambda: NOW)
        ms = MemoryStore(store=cp, enabled=True, clock=lambda: NOW)
        runner = ConversationRunner(store=cp, project_store=ps,
                                    conversation_store=cs, memory_store=ms,
                                    enabled=True, clock=lambda: NOW)
        return cp, ps, cs, ms, runner

    banner("1. project + conversation + authorized project memory")
    cp, ps, cs, ms, runner = open_stack()
    proj_a = ps.create(ALICE, ProjectRecordInput(title="Project Alpha"))
    proj_b = ps.create(BOB, ProjectRecordInput(title="Project Beta"))
    conv = cs.create(ALICE, ConversationRecordInput(title="storage chat",
                                                     project_id=proj_a.project_id))
    ps.add_member(ALICE, proj_a.project_id, principal_id="user:bob",
                  role=ProjectRole.VIEWER)
    oracle = ps.membership_oracle()
    ms.create(MemoryActorContext.for_principal(Principal(kind="user", name="alice"),
                                               project_role_fn=oracle),
              {"memory_type": "semantic",
               "content": "Project Alpha decision: use SQLite WAL for checkpoints",
               "project_id": proj_a.project_id})
    ms.create(MemoryActorContext.for_principal(Principal(kind="user", name="bob"),
                                               project_role_fn=oracle),
              {"memory_type": "semantic",
               "content": "Project Beta private note: budget figure is 42 units",
               "project_id": proj_b.project_id})
    cp.create_run(run_id="run_demo", owner=SUP, task="demo", agent="supervisor",
                  model="fake")
    binding = resolve_binding(store=cp, project_store=ps, conversation_store=cs,
                              run_id="run_demo", conversation_id=conv.conversation_id,
                              principal_id="user:alice", supervisor_id=SUP,
                              project_id=proj_a.project_id,
                              agent_ids=("agent:researcher",), now=NOW)
    print(f"project={proj_a.project_id} conversation={conv.conversation_id}")
    print(f"binding: initiator={binding.initiator} run_owner={binding.run_owner} "
          f"lease_gen={binding.lease_generation}")

    banner("2. FakeLLM turn: persist user msg, bounded context w/ memory, persist reply")
    fake = FakeLLM(handler=lambda msgs: "Use SQLite in WAL mode (project decision).")
    r1 = runner.execute_turn(binding, ConversationMessageInput(
        content="Which journal mode should we use?"),
        idempotency_key="demo-1", executor=fake.complete,
        memory_query="journal mode storage WAL")
    prompt = "\n".join(m.content for m in fake.calls[0])
    print(f"turn status={r1.status} dispatched={r1.dispatched} "
          f"model_calls={len(fake.calls)}")
    print(f"context: {r1.context_bytes}B ~{r1.context_tokens_est} tokens, "
          f"history={r1.history_count}, memories={len(r1.memory_ids)}")
    print(f"memory in context: {'SQLite WAL' in prompt}; "
          f"project-B secret leaked: {'42 units' in prompt}")
    print(f"user msg seq={r1.user_message.seq} role={r1.user_message.role.value}; "
          f"assistant seq={r1.assistant_message.seq} "
          f"status={r1.assistant_message.status.value} run={r1.assistant_message.run_id}")

    banner("3. close + reopen the same database, continue the conversation")
    cp._conn.close()
    cp, ps, cs, ms, runner = open_stack()
    binding = resolve_binding(store=cp, project_store=ps, conversation_store=cs,
                              run_id="run_demo", conversation_id=conv.conversation_id,
                              principal_id="user:alice", supervisor_id=SUP,
                              project_id=proj_a.project_id,
                              agent_ids=("agent:researcher",), now=NOW)
    fake2 = FakeLLM(handler=lambda msgs: "Confirmed: WAL, as recorded earlier.")
    r2 = runner.execute_turn(binding, ConversationMessageInput(
        content="And what did we decide earlier?"),
        idempotency_key="demo-2", executor=fake2.complete,
        memory_query="WAL decision")
    hist = cs.history(ALICE, conv.conversation_id, HistoryQuery(limit=10))
    print(f"after reopen: status={r2.status} history_seqs={[m.seq for m in hist.messages]}")
    print(f"reopened turn saw memory: {bool(r2.memory_ids)}, "
          f"history_count={r2.history_count}, truncated={r2.history_truncated}")
    # duplicate submission is a replay with zero extra model calls
    r3 = runner.execute_turn(binding, ConversationMessageInput(
        content="And what did we decide earlier?"),
        idempotency_key="demo-2", executor=fake2.complete)
    print(f"duplicate submission: status={r3.status} extra_model_calls="
          f"{len(fake2.calls) - 1} (must be 0)")

    banner("4. specialist context sharing (least privilege)")
    sb = runner.build_specialist_context(binding, "agent:researcher",
                                         "summarize the storage decision",
                                         system_prompt="You are a specialist.",
                                         memory_query="WAL")
    stext = "\n".join(m.content for m in sb.messages)
    print(f"specialist ctx bytes={sb.context_bytes} memories={len(sb.memory_ids)}; "
          f"alpha memory present: {'SQLite WAL' in stext}; "
          f"beta secret absent: {'42 units' not in stext}")

    banner("5. isolation: bob (viewer on Alpha, owner of Beta) sees only Beta")
    bob_conv_b = cs.create(BOB, ConversationRecordInput(title="beta chat",
                                                         project_id=proj_b.project_id))
    print(f"bob reads Alpha conversation: {cs.get(BOB, conv.conversation_id) is not None} "
          f"(viewer may read project convs: True expected)")
    try:
        cs.history(BOB, conv.conversation_id, HistoryQuery())
        print("bob history on Alpha conv: allowed (viewer read-only)")
    except Exception as e:
        print(f"bob history on Alpha conv: denied ({type(e).__name__})")
    print(f"bob's own Beta conv visible: {cs.get(BOB, bob_conv_b.conversation_id) is not None}")

    banner("6. diagnostics (no secrets)")
    print(f"project stats: {ps.stats()}")
    print(f"conversation stats: {cs.stats()}")
    print(f"memory counters: {ms.verify_counters()}")
    print(f"conversation counters: {cs.verify_counters()['ok']}")
    audits = cp._conn.execute(
        "SELECT op, actor, outcome, reason_code FROM conversation_audit "
        "ORDER BY seq DESC LIMIT 5").fetchall()
    print("recent conversation audit rows:")
    for a in audits:
        print(f"  op={a['op']} actor={a['actor']} outcome={a['outcome']} "
              f"reason={a['reason_code']}")
    print("\nDEMO OK — offline, zero cost, synthetic content only.")


if __name__ == "__main__":
    main()
