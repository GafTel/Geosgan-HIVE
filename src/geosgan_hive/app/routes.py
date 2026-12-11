"""M6 /v1 endpoint contracts. Strict pydantic models (extra="forbid") on every
request/response; unknown fields and unknown operations are rejected.

Auth: every endpoint except /v1/health requires a bearer token. Operators have
full access; clients only their OWN runs (object-level authorization on every
endpoint; run ids are identifiers, not credentials).
"""

from __future__ import annotations

import json
import time
import uuid
from typing import Any

from fastapi import Depends, Header, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from .. import __version__
from ..checkpoints import SCHEMA_VERSION, ExecutionState
from ..memory.transfer import MAX_TRANSFER_BYTES
from .runtime import ApiRuntime
from .security import error_body

MAX_LIST = 200


# ---- request models (strict) ------------------------------------------------------

class SubmitRunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task: str = Field(min_length=1, max_length=20_000)
    agent: str | None = Field(default=None, max_length=64)
    model: str | None = Field(default=None, min_length=1, max_length=256)
    idempotency_key: str = Field(min_length=1, max_length=128,
                                 pattern=r"^[A-Za-z0-9._:-]{1,128}$")


class ApprovalDecisionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    decision: str = Field(pattern=r"^(approve|deny|cancel)$")
    reason: str = Field(default="", max_length=500)


class ResumeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    lease_generation: int = Field(strict=True, ge=0, le=2**63 - 1)


class RecoverRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    owner: str = Field(default="api-operator", max_length=64)


# ---- helpers -----------------------------------------------------------------------

def _public_run(row) -> dict[str, Any]:
    return {
        "run_id": row.run_id, "state": row.state, "task": row.task,
        "agent": row.agent, "model": row.model, "step_count": row.step_count,
        "attempts": row.attempts, "error": row.error, "result": row.result,
        "created_at": row.created_at, "updated_at": row.updated_at,
        "next_attempt_at": row.next_attempt_at, "deadline_at": row.deadline_at,
        "lease_generation": row.lease_generation,
        "physical_reserved": row.physical_reserved,
        "tool_reservations": row.tool_reservations,
    }


def _public_approval(row: dict[str, Any]) -> dict[str, Any]:
    """Redacted approval view: hashes/ids only — never raw preconditions."""
    return {
        "approval_id": row.get("approval_id"), "status": row.get("status"),
        "tool": row.get("tool"), "agent": row.get("agent"),
        "run_id": row.get("run_id"), "operation": row.get("operation"),
        "target": row.get("target"), "args_sha256": row.get("args_sha256"),
        "preview": row.get("preview"),
        "tool_version": row.get("tool_version"), "cost_class": row.get("cost_class"),
        "created_at": row.get("created_at"), "decided_at": row.get("decided_at"),
        "decided_by": row.get("decided_by"), "expires_at": row.get("expires_at"),
    }


def _events_for_run(rt: ApiRuntime, run_id: str, after: int, limit: int) -> list[dict]:
    """Bounded durable event list for a run: run state + tool ledger + approvals.
    No in-memory per-client queues; pure reads from SQLite."""
    out: list[dict] = []
    row = rt.store.get(run_id)
    if row is not None:
        out.append({"seq": 0, "type": "run_state", "at": row.updated_at,
                    "data": {"state": row.state, "step_count": row.step_count}})
    seq = 1
    for e in rt.store.ledger_list(run_id=run_id):
        out.append({"seq": seq, "type": "tool_execution", "at": e.get("requested_at"),
                    "data": {"execution_id": e.get("execution_id"), "tool": e.get("tool"),
                             "status": e.get("status"),
                             "output_bytes": e.get("output_bytes"),
                             "approval_id": e.get("approval_id")}})
        seq += 1
    for a in rt.store.list_approvals(run_id=run_id):
        out.append({"seq": seq, "type": "approval", "at": a.get("created_at"),
                    "data": _public_approval(a)})
        seq += 1
    return out[after: after + limit]


def register_routes(app: Any, rt: ApiRuntime) -> None:
    """Attach all /v1 routes. `app` is the FastAPI instance (lazy extra)."""
    cfg = rt.server_config

    # ---- auth dependency -------------------------------------------------------
    def get_auth(request: Request,
                 authorization: str | None = Header(default=None)) -> Any:
        ctx = rt.authenticator.authenticate(authorization)
        if ctx is None:
            raise HTTPException(status_code=401, detail=error_body(401))
        if not rt.rate_limiter.allow(ctx.identity):
            raise HTTPException(status_code=429, detail=error_body(429))
        return ctx

    def get_operator(auth=Depends(get_auth)) -> Any:
        if not auth.is_operator:
            raise HTTPException(status_code=403, detail=error_body(403))
        return auth

    def owned_run(run_id: str, auth=Depends(get_auth)) -> str:
        if not rt.can_access_run(run_id, auth):
            # do not leak existence across identities
            raise HTTPException(status_code=404, detail=error_body(404))
        return run_id

    if cfg.memory_enabled:
        from .memory_routes import register_memory_routes

        register_memory_routes(app, rt, get_auth, get_operator)

    # ---- health / readiness / capabilities --------------------------------------
    @app.get("/v1/health")
    def health():
        return {"status": "ok"}

    @app.get("/v1/ready")
    def ready(auth=Depends(get_auth)):
        return {"ready": True, "schema_version": SCHEMA_VERSION, "version": __version__}

    @app.get("/v1/capabilities")
    def capabilities(auth=Depends(get_auth)):
        hc = rt.hive_config
        return {
            "version": __version__,
            "operator": auth.is_operator,
            "zero_cost": bool(hc.cloud is not None and hc.cloud.zero_cost),
            "resource_profile": cfg.resource_profile,
            "zero_cost_local_providers": ["ollama"],
            "agents": [
                {"name": a.name, "model": a.model,
                 "selectable_models": rt.selectable_models(a.name),
                 "tools": sorted(a.permissions.allowed_tools)
                 if a.permissions.allow_tools else []}
                for a in hc.agents
            ],
            "supervisor": {"name": hc.supervisor.name, "model": hc.supervisor.model,
                           "selectable_models": rt.selectable_models(None)},
            "tools_enabled": list(hc.tools.enabled) if hc.tools else [],
            "apis_enabled": list(hc.apis.enabled) if hc.apis else [],
            "documents_enabled": bool(hc.documents and hc.documents.enabled),
            "memory_enabled": cfg.memory_enabled,
            "sensitive_notes_enabled": cfg.memory_enabled and cfg.sensitive_notes_enabled,
            "memory_import_max_bytes": min(cfg.max_body_bytes, MAX_TRANSFER_BYTES),
            "mcp": {"configured": bool(hc.mcp and hc.mcp.enabled),
                    "production_dispatch": False,  # blocked in this release
                    "arbitrary_stdio": False},
        }

    # ---- runs ---------------------------------------------------------------------
    @app.post("/v1/runs", status_code=202)
    async def submit_run(req: SubmitRunRequest, request: Request,
                         auth=Depends(get_auth)):
        if len(req.task) > cfg.max_task_chars:
            raise HTTPException(422, detail=error_body(
                422, "task exceeds the resource profile limit"))
        if req.agent is not None and req.agent not in {a.name for a in rt.hive_config.agents} \
                and req.agent != rt.hive_config.supervisor.name:
            raise HTTPException(status_code=422, detail=error_body(
                422, "unknown agent — rejected"))
        if req.model is not None and req.model not in rt.selectable_models(req.agent):
            raise HTTPException(422, detail=error_body(422, "model is unavailable for this agent"))
        override = {"model": req.model} if req.model is not None else {}
        body = await request.body()
        if len(body) > cfg.max_body_bytes:
            raise HTTPException(status_code=413, detail=error_body(413))
        run_id = uuid.uuid4().hex
        status, orig = rt.claim_submission(auth, req.idempotency_key, body, run_id)
        if status == "conflict":
            raise HTTPException(status_code=409, detail=error_body(
                409, "idempotency key reused with a different payload"))
        if status == "replay":
            # M7-B: safe resolution for a crash between the idempotency claim and
            # run creation — if the claimed run was never created and no worker
            # holds it, re-enqueue it (the claim guarantees a single logical
            # submission and no execution ever started for a nonexistent run).
            row = rt.store.get(orig)
            if row is None and orig not in rt._active:
                try:
                    rt.submit_run(run_id=orig, task=req.task, agent=req.agent,
                                  auth=auth, **override)
                except RuntimeError:
                    pass  # queue full: the original submission stays claimable
            return JSONResponse(status_code=202, content={
                "run_id": orig, "state": "replayed", "idempotent": True})
        try:
            rt.submit_run(run_id=run_id, task=req.task, agent=req.agent, auth=auth, **override)
        except RuntimeError:
            raise HTTPException(status_code=429, detail=error_body(
                429, "run queue full — try later")) from None
        return {"run_id": run_id, "state": "queued", "idempotent": False}

    @app.get("/v1/runs")
    def list_runs(auth=Depends(get_auth)):
        rows = rt.store.list_runs()
        if not auth.is_operator:
            rows = [r for r in rows
                    if rt.store.get_run_owner(r.run_id) == auth.raw_digest]
        return {"runs": [_public_run(r) for r in rows[:MAX_LIST]],
                "truncated": len(rows) > MAX_LIST}

    @app.get("/v1/runs/suspended")
    def list_suspended(auth=Depends(get_operator)):
        rows = [r for r in rt.store.list_runs()
                if r.state in (ExecutionState.WAITING_FOR_PROVIDER.value,
                               ExecutionState.READY_TO_RESUME.value,
                               ExecutionState.PAUSED.value)]
        return {"suspended": [_public_run(r) for r in rows[:MAX_LIST]]}

    @app.post("/v1/runs/{run_id}/recover")
    def recover_run(run_id: str, req: RecoverRequest, auth=Depends(get_operator)):
        """Operator-only lease takeover (existing takeover_lease_gen path)."""
        gen = rt.store.takeover_lease_gen(run_id, req.owner)
        if gen is None:
            raise HTTPException(status_code=409, detail=error_body(
                409, "run has a live lease or is not recoverable — fail closed"))
        return {"run_id": run_id, "lease_generation": gen, "state": "running"}

    @app.post("/v1/runs/{run_id}/resume", status_code=202)
    def resume_run(run_id: str, req: ResumeRequest, auth=Depends(get_operator)):
        row = rt.store.get(run_id)
        if row is None:
            raise HTTPException(404, detail=error_body(404))
        if row.lease_generation != req.lease_generation or not rt.recovery_available(row):
            raise HTTPException(409, detail=error_body(409, "checkpoint is not ready to resume"))
        try:
            queued = rt.submit_recovery(run_id, generation=req.lease_generation)
        except RuntimeError:
            raise HTTPException(429, detail=error_body(429, "run queue full — try later")) from None
        return {"run_id": run_id, "queued": queued}

    @app.post("/v1/runs/{run_id}/pause", status_code=202)
    def pause_run(req: ResumeRequest, run_id: str = Depends(owned_run)):
        if not rt.request_pause(run_id, generation=req.lease_generation):
            raise HTTPException(409, detail=error_body(409, "run is not available to pause"))
        return {"run_id": run_id, "pause_requested": True}

    @app.get("/v1/runs/{run_id}")
    def get_run(run_id: str = Depends(owned_run), auth=Depends(get_auth)):
        row = rt.store.get(run_id)
        if row is None:
            if rt.store.get_run_owner(run_id) is None:
                raise HTTPException(status_code=404, detail=error_body(404))
            # claimed but not yet created by the worker
            return {"run_id": run_id, "state": "queued", "task": None, "agent": None,
                    "model": None, "step_count": 0, "attempts": 0, "error": None,
                    "result": None, "created_at": None, "updated_at": None,
                    "next_attempt_at": None, "deadline_at": None,
                    "lease_generation": 0, "physical_reserved": 0,
                    "tool_reservations": 0}
        recovery_available = auth.is_operator and rt.recovery_available(row)
        recovery_pending = recovery_available and rt.recovery_pending(run_id)
        pause_pending = rt.pause_pending(row)
        return {**_public_run(row), "recovery_pending": recovery_pending,
                "recovery_available": recovery_available and not recovery_pending,
                "pause_available": pause_pending is False, "pause_pending": pause_pending is True}

    @app.get("/v1/runs/{run_id}/events")
    def get_events(run_id: str = Depends(owned_run),
                   after: int = 0, limit: int = 100):
        limit = min(max(limit, 1), cfg.max_events_per_request)
        evs = _events_for_run(rt, run_id, max(after, 0), limit)
        return {"events": evs, "next_after": (evs[-1]["seq"] + 1) if evs else after}

    @app.get("/v1/runs/{run_id}/events/stream")
    async def events_stream(run_id: str = Depends(owned_run)):
        """Bounded SSE: concurrent-stream cap, max duration, max events, heartbeat.
        Reconnect = resume with ?after=<next_after>; gaps are explicit."""
        token = rt.try_acquire_stream()
        if token is None:
            raise HTTPException(status_code=429, detail=error_body(
                429, "too many concurrent streams"))

        async def gen():
            after = 0
            sent = 0
            deadline = time.monotonic() + cfg.sse_max_duration_seconds
            last_hb = time.monotonic()
            try:
                while time.monotonic() < deadline:
                    evs = _events_for_run(rt, run_id, after, cfg.max_events_per_request)
                    for e in evs:
                        payload = json.dumps(e)[: cfg.max_response_bytes]
                        yield f"event: {e['type']}\ndata: {payload}\n\n"
                        after = e["seq"] + 1
                        sent += 1
                        if sent >= cfg.max_events_per_request * 10:
                            yield "event: limit\ndata: {\"code\":\"event_limit\"}\n\n"
                            return
                    row = rt.store.get(run_id)
                    if row is not None and row.state in (
                            ExecutionState.COMPLETED.value, ExecutionState.FAILED.value,
                            ExecutionState.CANCELLED.value):
                        yield f'event: terminal\ndata: {{"state":"{row.state}"}}\n\n' 
                        return
                    if time.monotonic() - last_hb >= cfg.sse_heartbeat_seconds:
                        yield ": heartbeat\n\n"
                        last_hb = time.monotonic()
                    await _sleep(cfg.sse_poll_seconds)
                yield "event: timeout\ndata: {\"code\":\"stream_duration_limit\"}\n\n"
            finally:
                rt.release_stream(token)

        return StreamingResponse(gen(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-store",
                                          "X-Content-Type-Options": "nosniff"})

    @app.post("/v1/runs/{run_id}/cancel")
    def cancel_run(run_id: str = Depends(owned_run)):
        ok = rt.request_cancel(run_id)
        return {"run_id": run_id, "cancel_requested": ok}

    # ---- approvals ------------------------------------------------------------------
    @app.get("/v1/approvals")
    def list_approvals(run_id: str | None = None, status: str | None = None,
                       auth=Depends(get_auth)):
        if run_id is not None:
            owned_run(run_id, auth)
        elif not auth.is_operator:
            raise HTTPException(status_code=403, detail=error_body(403))
        rows = rt.store.list_approvals(run_id=run_id, status=status)
        return {"approvals": [_public_approval(r) for r in rows[:MAX_LIST]]}

    @app.get("/v1/approvals/{approval_id}")
    def get_approval(approval_id: str, auth=Depends(get_auth)):
        row = rt.store.get_approval(approval_id)
        if row is None:
            raise HTTPException(status_code=404, detail=error_body(404))
        if not auth.is_operator and not rt.can_access_run(row.get("run_id") or "", auth):
            raise HTTPException(status_code=404, detail=error_body(404))
        return _public_approval(row)

    @app.post("/v1/approvals/{approval_id}/decision")
    def decide_approval(approval_id: str, req: ApprovalDecisionRequest,
                        auth=Depends(get_operator)):
        """Operator-only decision through the EXISTING ApprovalManager path.
        Approval never overrides a DENIED policy decision (gateway-side)."""
        row = rt.store.get_approval(approval_id)
        if row is None:
            raise HTTPException(status_code=404, detail=error_body(404))
        approve = req.decision == "approve"
        from ..errors import ApprovalError

        try:
            ok = rt.approval_manager.decide(
                approval_id, approve=approve,
                operator=f"api:{auth.identity}"
                + (f" ({req.reason})" if req.reason else ""))
        except ApprovalError:
            raise HTTPException(status_code=409, detail=error_body(
                409, "approval not pending or already decided")) from None
        if not ok:
            raise HTTPException(status_code=409, detail=error_body(
                409, "approval not pending or already decided"))
        return {"approval_id": approval_id, "decision": req.decision}

    # ---- sources / citations / artifacts ---------------------------------------------
    def _owned_source(source_id: str, auth) -> dict[str, Any]:
        d = rt.source_registry.get(source_id)  # operator-scope read…
        if d is None:
            raise HTTPException(status_code=404, detail=error_body(404))
        # …then object-level authorization: operator, or owner of the source's run
        if not auth.is_operator:
            rid = d.get("run_id")
            if not rid or not rt.can_access_run(rid, auth):
                raise HTTPException(status_code=404, detail=error_body(404))
            vis = d.get("visibility")
            if vis not in ("run", "team"):
                raise HTTPException(status_code=404, detail=error_body(404))
        if d.get("expired"):
            raise HTTPException(status_code=404, detail=error_body(404))
        return d

    @app.get("/v1/sources")
    def list_sources(run_id: str | None = None, auth=Depends(get_auth)):
        if run_id is not None:
            owned_run(run_id, auth)
        elif not auth.is_operator:
            raise HTTPException(403, detail=error_body(403))
        rows = rt.source_registry.list(run_id=run_id)
        out = []
        for d in rows[:MAX_LIST]:
            if not auth.is_operator:
                if d.get("run_id") != run_id or d.get("visibility") not in ("run", "team"):
                    continue
            out.append({k: d.get(k) for k in (
                "source_id", "source_type", "provider", "locator", "retrieved_at",
                "license", "attribution", "origin_kind", "visibility", "expired")}
                | {"offline_loopback_fixture": _prov_flag(d)})
        return {"sources": out}

    @app.get("/v1/sources/{source_id}")
    def get_source(source_id: str, auth=Depends(get_auth)):
        d = _owned_source(source_id, auth)
        return ({k: d.get(k) for k in (
            "source_id", "source_type", "provider", "locator", "retrieved_at",
            "content_sha256", "raw_sha256", "license", "attribution",
            "origin_kind", "visibility", "expired", "run_id", "agent_id")}
            | {"offline_loopback_fixture": _prov_flag(d),
               "citation": rt.source_registry.cite(source_id)})

    @app.get("/v1/sources/{source_id}/excerpt")
    def source_excerpt(source_id: str, max_chars: int = 500, auth=Depends(get_auth)):
        _owned_source(source_id, auth)
        max_chars = min(max(max_chars, 1), 2000)
        ex = rt.source_registry.excerpt(source_id, max_chars=max_chars)
        return {"source_id": source_id, "available": ex["available"],
                "integrity": ex["integrity"], "excerpt": ex.get("excerpt", "")}

    @app.get("/v1/sources/{source_id}/download")
    def source_download(source_id: str, auth=Depends(get_auth)):
        """Authorized artifact download: workspace-stored source content only,
        via the sandbox safe-read primitive (traversal/symlink rejected there),
        exact-byte integrity verified against content_sha256."""
        import hashlib

        from ..errors import CheckpointError, SandboxViolationError

        d = _owned_source(source_id, auth)
        rel = d.get("workspace_relpath")
        if d.get("storage") != "workspace" or not rel:
            raise HTTPException(status_code=409, detail=error_body(
                409, "source has no downloadable artifact (metadata-only)"))
        try:
            size, path = rt.sandbox.open_read(rel, max_bytes=cfg.max_artifact_bytes)
        except (SandboxViolationError, CheckpointError):
            # traversal/symlink/unauthorized path — rejected, never detailed
            raise HTTPException(status_code=403, detail=error_body(403)) from None
        with open(path, "rb") as fh:
            data = fh.read(cfg.max_artifact_bytes + 1)
        if len(data) > cfg.max_artifact_bytes:
            raise HTTPException(status_code=413, detail=error_body(413))
        sha = hashlib.sha256(data).hexdigest()
        if d.get("content_sha256") and sha != d["content_sha256"]:
            raise HTTPException(status_code=409, detail=error_body(
                409, "artifact integrity check failed — fail closed"))
        fname = rel.replace("/", "_")
        return StreamingResponse(
            iter([data]), media_type="application/octet-stream",
            headers={"Content-Disposition": f'attachment; filename="{fname}"',
                     "X-Content-Type-Options": "nosniff",
                     "X-Artifact-Sha256": sha,
                     "Content-Length": str(len(data))})

    # ---- usage ---------------------------------------------------------------------
    @app.get("/v1/providers")
    def providers(auth=Depends(get_operator)):
        return rt.provider_snapshot()

    @app.get("/v1/resources")
    def resources(auth=Depends(get_operator)):
        return rt.resource_snapshot()

    @app.get("/v1/usage")
    def usage(run_id: str | None = None, auth=Depends(get_auth)):
        if run_id is not None:
            owned_run(run_id, auth)
            row = rt.store.get(run_id)
            run_usage = {"physical_reserved": row.physical_reserved,
                         "tool_reservations": row.tool_reservations,
                         "executions": len(rt.store.ledger_list(run_id=run_id)),
                         "approvals": len(rt.store.list_approvals(run_id=run_id))}
        else:
            if not auth.is_operator:
                raise HTTPException(status_code=403, detail=error_body(403))
            run_usage = None
        totals = rt.tracker.summary_by_agent() if auth.is_operator else {}
        return {"usage_by_agent": {k: v.model_dump() for k, v in totals.items()},
                "run": run_usage}


def _prov_flag(d: dict[str, Any]) -> bool:
    try:
        prov = json.loads(d.get("provenance_json") or "{}")
    except (ValueError, TypeError):
        return False
    return bool(prov.get("offline_loopback_fixture", False))


async def _sleep(seconds: float) -> None:
    import anyio

    await anyio.sleep(seconds)
