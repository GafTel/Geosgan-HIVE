"""M6 runtime: the application API is a thin facade over the EXISTING engines —
CheckpointStore, ToolGateway/ToolPolicy (via build_tool_gateway), ApprovalManager,
SourceRegistry, UsageTracker, supervisor/orchestrator (build_team). No parallel
supervisor, execution engine, authorization engine, approval manager or
persistence system exists here.

Run execution happens in a bounded worker pool (one process; sequential execution
remains supported by the orchestrator). Client disconnect never cancels or
restarts a run: submission is durable (store) and execution continues; cancel is
explicit only.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from ..agent_config import HiveConfig
from ..approvals import ApprovalManager
from ..checkpoints import CheckpointStore, ExecutionState, PersistMode, RunCheckpoint
from ..cloud_profiles import (
    ZERO_COST_RELEASE_LOCAL_PROVIDERS,
    BillingEnforcement,
    CloudProfileRegistry,
)
from ..fallback import FallbackMode
from ..sources import SourceRegistry
from ..tool_factory import build_tool_gateway
from ..usage import UsageTracker
from .config import ApiServerConfig
from .security import Authenticator, RateLimiter, token_digest

if TYPE_CHECKING:
    from ..memory.integration import TurnResult
    from ..messages import Message



#: canonical digest of an idempotent submission payload (identity is bound by
#: the caller; the digest covers ONLY the canonical request body)
def submission_digest(body: bytes) -> str:
    return hashlib.sha256(body).hexdigest()


@dataclass
class ApiRuntime:
    """Shared state for the /v1 API. `llm_gateway` is injectable so offline
    tests/demos can bind scripted fake LLMs; production wires ModelGateway."""

    hive_config: HiveConfig
    store: CheckpointStore
    llm_gateway: Any
    server_config: ApiServerConfig
    tracker: UsageTracker = field(default_factory=UsageTracker)
    approval_manager: ApprovalManager | None = None
    tool_gateway: Any = None
    source_registry: Any = None
    sandbox: Any = None
    #: offline-test hook: agent name -> scripted LLM (FakeLLM). None in prod.
    llm_factory: Callable[[str], Any] | None = None
    run_gateway_factory: Callable[[], Any] | None = None
    authenticator: Authenticator | None = None
    rate_limiter: RateLimiter | None = None
    _executor: ThreadPoolExecutor | None = None
    _pending: threading.Semaphore | None = None
    _runs_lock: threading.Lock = field(default_factory=threading.Lock)
    _active: dict[str, Any] = field(default_factory=dict)   # run_id -> Future
    _cancel_events: dict[str, threading.Event] = field(default_factory=dict)
    _pause_events: dict[str, threading.Event] = field(default_factory=dict)
    _streams: set[str] = field(default_factory=set)
    _streams_lock: threading.Lock = field(default_factory=threading.Lock)

    def __post_init__(self) -> None:
        if self.approval_manager is None:
            self.approval_manager = ApprovalManager(self.store)
        if self.tool_gateway is None:
            self.tool_gateway = build_tool_gateway(
                self.hive_config, store=self.store,
                approval_manager=self.approval_manager,
                lease_lookup=self.store.get)
        if self.source_registry is None:
            self.source_registry = SourceRegistry(self.store)
        if self.sandbox is None:
            from ..tool_factory import build_tool_catalog
            _catalog, self.sandbox = build_tool_catalog(self.hive_config)
        if self.authenticator is None:
            tokens = self.server_config.load_tokens()
            self.authenticator = Authenticator(tokens)
            # persist ONLY digests (role + digest), never raw tokens
            for key, tok in tokens.items():
                role = "operator" if key == "operator" else "client"
                self.store.meta_put(f"apitoken:{token_digest(tok)}",
                                    json.dumps({"role": role}))
        if self.rate_limiter is None:
            self.rate_limiter = RateLimiter(self.server_config.rate_limit_per_minute)
        self._executor = ThreadPoolExecutor(
            max_workers=self.server_config.max_concurrent_runs,
            thread_name_prefix="hive-run")
        self._pending = threading.Semaphore(self.server_config.max_pending_runs)

    # ---- run ownership -------------------------------------------------------

    def set_owner(self, run_id: str, auth) -> None:
        self.store.set_run_owner(run_id, auth.raw_digest)

    def can_access_run(self, run_id: str, auth) -> bool:
        """Object-level authorization: operators access everything; clients only
        runs they created. Run ids are identifiers, not credentials."""
        if auth.is_operator:
            return True
        return self.store.get_run_owner(run_id) == auth.raw_digest

    # ---- idempotent submission -------------------------------------------------

    def claim_submission(self, auth, idem_key: str, body: bytes,
                         run_id: str, *, conversation: bool = False) -> tuple[str, str | None]:
        """Returns ("created"|"replay"|"conflict", run_id). Durable across
        restarts via the meta table (schema v13); concurrent duplicates are
        atomic under the store lock. The caller generates run_id first; on
        "replay" the ORIGINAL run_id is returned and the new one is discarded."""
        identity = f"{auth.raw_digest}:turn" if conversation else auth.raw_digest
        return self.store.idem_claim(identity=identity, key=idem_key,
                                     digest=submission_digest(body), run_id=run_id)

    # ---- execution ---------------------------------------------------------------

    def selectable_models(self, agent: str | None) -> tuple[str, ...]:
        """Advertise only operator-approved choices that pass the local policy."""
        config = self.hive_config
        if not config.cloud or not config.cloud.zero_cost or config.routing is not None:
            return ()
        if any((role.fallback or config.fallback).mode in (FallbackMode.WAIT, FallbackMode.HYBRID)
               for role in (config.supervisor, *config.agents)):
            return ()  # recovery reconstructs the team from configured defaults
        if agent is None or agent == config.supervisor.name:
            spec = config.supervisor
        else:
            spec = next((item for item in config.agents if item.name == agent), None)
        if spec is None or not spec.selectable_models:
            return ()
        registry = CloudProfileRegistry.from_config(config.cloud)
        now = datetime.now(UTC)
        choices = []
        for model in dict.fromkeys(spec.selectable_models):
            profile = registry.profile_for(model)
            evidence = profile.verification_evidence if profile else None
            if (model.startswith("ollama/")
                    and evidence is not None
                    and evidence.billing_enforcement == BillingEnforcement.LOCAL_INFERENCE
                    and registry.live_dispatch_eligible(model, now=now)[0]):
                choices.append(model)
        return tuple(choices)

    def submit_run(self, *, run_id: str, task: str, agent: str | None,
                   auth, conversation_turn: Callable[
                       [str, str, Callable[[list[Message]], str], str, threading.Event],
                         TurnResult
                   ] | None = None, model: str | None = None) -> None:
        """Record ownership (durable meta) and enqueue execution. The run row
        itself is created by the orchestrator (supervisor.run) inside the
        worker — the idempotency claim + ownership record are already durable
        before that, so a crash between claim and execution never duplicates."""
        ev = threading.Event()

        def execute():
            if model is not None:
                self._execute_run(run_id, task, agent, ev, model=model)
            elif conversation_turn is None:
                self._execute_run(run_id, task, agent, ev)
            else:
                self._execute_run(run_id, task, agent, ev, conversation_turn)

        cloud = self.hive_config.cloud
        pause_event = None
        if (conversation_turn is None and agent in (None, self.hive_config.supervisor.name)
                and model is None and self.store.persist_mode == PersistMode.RESUMABLE
                and cloud is not None and cloud.zero_cost):
            pause_event = threading.Event()
        self._enqueue(run_id, execute, cancel_event=ev, pause_event=pause_event,
                      on_accept=lambda: self.set_owner(run_id, auth),
                      new_only=conversation_turn is not None)

    def _enqueue(self, run_id: str, execute: Callable[[], None], *,
                 cancel_event: threading.Event | None = None,
                 pause_event: threading.Event | None = None,
                 on_accept: Callable[[], None] | None = None,
                 new_only: bool = False) -> bool:
        def work():
            try:
                execute()
            finally:
                with self._runs_lock:
                    self._active.pop(run_id, None)
                    self._cancel_events.pop(run_id, None)
                    self._pause_events.pop(run_id, None)
                    self._pending.release()

        with self._runs_lock:
            if run_id in self._active or (new_only and self.store.get(run_id) is not None):
                return False
            if not self._pending.acquire(blocking=False):
                raise RuntimeError("run queue full — try later")
            try:
                if on_accept is not None:
                    on_accept()
                if cancel_event is not None:
                    self._cancel_events[run_id] = cancel_event
                if pause_event is not None:
                    self._pause_events[run_id] = pause_event
                self._active[run_id] = self._executor.submit(work)
            except BaseException:
                self._cancel_events.pop(run_id, None)
                self._pause_events.pop(run_id, None)
                self._pending.release()
                raise
            return True

    def pause_pending(self, row: RunCheckpoint) -> bool | None:
        if row.state != ExecutionState.RUNNING or row.persist_mode != PersistMode.RESUMABLE:
            return None
        with self._runs_lock:
            event = self._pause_events.get(row.run_id)
            return event.is_set() if event is not None else None

    def request_pause(self, run_id: str, *, generation: int) -> bool:
        with self._runs_lock:
            event = self._pause_events.get(run_id)
            row = self.store.get(run_id) if event is not None else None
            if (row is None or row.state != ExecutionState.RUNNING
                    or row.persist_mode != PersistMode.RESUMABLE
                    or row.lease_generation != generation):
                return False
            event.set()
            return True

    def recovery_pending(self, run_id: str) -> bool:
        with self._runs_lock:
            return run_id in self._active

    def recovery_available(self, row: RunCheckpoint) -> bool:
        if (row.state not in (ExecutionState.WAITING_FOR_PROVIDER, ExecutionState.READY_TO_RESUME,
                              ExecutionState.PAUSED)
                or row.persist_mode != PersistMode.RESUMABLE
                or row.transcript_json is None):
            return False
        if row.state == ExecutionState.PAUSED and (
            row.config_json != self.hive_config.model_dump_json()
        ):
            return False
        now = self.store.utcnow()
        try:
            if row.next_attempt_at and datetime.fromisoformat(row.next_attempt_at) > now:
                return False
            if row.deadline_at and datetime.fromisoformat(row.deadline_at) <= now:
                return False
            if row.lease_owner is not None and (
                row.lease_expires_at is None or datetime.fromisoformat(row.lease_expires_at) > now
            ):
                return False
        except (ValueError, TypeError):
            return False
        return True

    def submit_recovery(self, run_id: str, *, generation: int) -> bool:
        """Queue this exact checkpoint without replacing its API owner."""
        def recover():
            try:
                supervisor = self._build_supervisor(self.hive_config)
                supervisor.resume(run_id, expected_generation=generation)
            except Exception as exc:
                print(f"[hive-api] recovery {run_id} failed: {type(exc).__name__}", flush=True)

        return self._enqueue(run_id, recover)

    def _build_supervisor(self, config: HiveConfig):
        from ..cloud_profiles import LocalOllamaAdapter
        from ..factory import build_team

        gateway = self.run_gateway_factory() if self.run_gateway_factory else self.llm_gateway
        supervisor, agents = build_team(
            config, gateway, self.tracker, checkpoint_store=self.store,
            cloud_adapter=LocalOllamaAdapter() if config.cloud is not None else None,
        )
        if self.llm_factory is not None:  # offline test/demo hook
            supervisor.llm = self.llm_factory("supervisor")
            for name, agent in agents.items():
                agent.llm = self.llm_factory(name)
        return supervisor

    def _execute_run(self, run_id: str, task: str, agent: str | None,
                     cancel_ev: threading.Event, conversation_turn: Callable[
                         [str, str, Callable[[list[Message]], str], str, threading.Event],
                         TurnResult
                     ] | None = None, *, model: str | None = None) -> None:
        # M7-B: queued-run cancellation — a cancel that arrived before the run
        # row existed is durably marked; the worker creates the run straight
        # into CANCELLED and never executes it (no silent execution after cancel)
        if self.store.meta_get(f"cancelreq:{run_id}"):
            try:
                self.store.create_run(run_id=run_id, owner="api:cancelled",
                                      task=task, agent=agent or "supervisor",
                                      model=self.hive_config.supervisor.model)
                self.store.cancel(run_id, reason="cancelled while queued (via API)")
            except Exception:
                pass
            return
        try:
            config = self.hive_config
            if model is not None:
                if agent is None or agent == config.supervisor.name:
                    config = config.model_copy(update={
                        "supervisor": config.supervisor.model_copy(update={"model": model}),
                    })
                else:
                    config = config.model_copy(update={"agents": [
                        spec.model_copy(update={"model": model}) if spec.name == agent else spec
                        for spec in config.agents
                    ]})
            supervisor = self._build_supervisor(config)
            selected_agent = agent if agent != self.hive_config.supervisor.name else None
            if conversation_turn is None:
                with self._runs_lock:
                    pause_event = self._pause_events.get(run_id)
                if pause_event is None:
                    supervisor.run(task, run_id=run_id, selected_agent=selected_agent)
                else:
                    supervisor.run(task, run_id=run_id, selected_agent=selected_agent,
                                   pause_requested=pause_event.is_set)
            else:
                supervisor.run(
                    task, run_id=run_id,
                    turn=lambda rid, lease, execute, prompt: conversation_turn(
                        rid, lease, execute, prompt, cancel_ev),
                )
        except sqlite3.IntegrityError:
            # M7-A1: run row already exists -> another runtime instance/process
            # owns this execution (atomic create_run fencing). Never touch its
            # state, never replay.
            return
        except Exception as exc:
            # The orchestrator owns the exact lease token needed to mark failure.
            print(f"[hive-api] run {run_id} failed: {type(exc).__name__}", flush=True)

    def request_cancel(self, run_id: str) -> bool:
        """Explicit cancellation only. Durable for queued runs (marker checked
        by the worker before creation/execution) and immediate for running
        ones (store CANCELLED + in-flight event). Never restarts or duplicates."""
        self.store.meta_put(f"cancelreq:{run_id}", "1")
        with self._runs_lock:
            ev = self._cancel_events.get(run_id)
        if ev is not None:
            ev.set()
        try:
            self.store.cancel(run_id, reason="cancelled via API")
        except Exception:
            return True  # queued run: the durable marker covers it
        return True

    # ---- bounded SSE stream registry -------------------------------------------

    def try_acquire_stream(self) -> str | None:
        """Returns a stream token, or None when the concurrent-stream cap is
        reached (bounded, per-client queues are never created)."""
        with self._streams_lock:
            if len(self._streams) >= self.server_config.max_concurrent_streams:
                return None
            token = uuid.uuid4().hex
            self._streams.add(token)
            return token

    def release_stream(self, token: str) -> None:
        with self._streams_lock:
            self._streams.discard(token)

    def provider_snapshot(self) -> dict[str, Any]:
        """Operator view of profile eligibility and HIVE's local quota counters."""
        cloud = self.hive_config.cloud
        if cloud is None:
            return {"zero_cost": False, "models": [], "local_quotas": []}
        registry = CloudProfileRegistry.from_config(cloud)
        now = self.store.utcnow()
        models = []
        quota_models: dict[tuple[str, str], list[str]] = {}
        for profile in cloud.profiles:
            for model in profile.models:
                eligible = (registry.live_dispatch_eligible(model, now=now)[0]
                            if registry.zero_cost else None)
                models.append({"id": model, "provider": profile.provider,
                               "profile_eligible": eligible})
                evidence = profile.verification_evidence
                pool = registry.quota_pool(model)
                if (registry.zero_cost and profile.provider in ZERO_COST_RELEASE_LOCAL_PROVIDERS
                        and pool and evidence
                        and evidence.billing_enforcement == BillingEnforcement.LOCAL_INFERENCE):
                    quota_models.setdefault((profile.provider, pool), []).append(model)
        return {
            "zero_cost": registry.zero_cost,
            "models": models,
            "local_quotas": [
                {"provider": provider, "models": grouped_models,
                 "windows": [
                     {**window, **{key: str(window[key])
                                   for key in ("limit", "used", "remaining")}}
                     for window in self.store.current_quota_windows(pool)
                 ]}
                for (provider, pool), grouped_models in quota_models.items()
            ],
        }

    def resource_snapshot(self) -> dict[str, int | float | str | None]:
        """On-demand process counters. No sampler runs in the background."""
        import time
        from pathlib import Path

        with self._runs_lock:
            pending = sum(not work.running() and not work.done() for work in self._active.values())
            running = sum(work.running() for work in self._active.values())
        with self._streams_lock:
            streams = len(self._streams)
        db_bytes = 0
        if self.store.path != ":memory:":
            for suffix in ("", "-wal", "-shm"):
                try:
                    db_bytes += Path(f"{self.store.path}{suffix}").stat().st_size
                except OSError:
                    continue
        rss = None
        try:
            with Path("/proc/self/status").open(encoding="utf-8") as status:
                for line in status:
                    if line.startswith("VmRSS:"):
                        rss = int(line.split()[1]) * 1024
                        break
        except (OSError, ValueError, IndexError):
            pass
        return {
            "profile": self.server_config.resource_profile,
            "running": running, "pending": pending, "streams": streams,
            "max_concurrent_runs": self.server_config.max_concurrent_runs,
            "storage_bytes": db_bytes, "application_rss_bytes": rss,
            "application_cpu_seconds": round(time.process_time(), 3),
        }

    def shutdown(self) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=True, cancel_futures=False)


def build_runtime(*, hive_config: HiveConfig, store: CheckpointStore, llm_gateway: Any,
                  server_config: ApiServerConfig, **kw) -> ApiRuntime:
    return ApiRuntime(hive_config=hive_config, store=store, llm_gateway=llm_gateway,
                      server_config=server_config, **kw)
