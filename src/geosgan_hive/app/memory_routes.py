"""Opt-in local application API for trusted memory and project repositories."""

import hashlib
from collections.abc import Callable
from contextlib import contextmanager
from typing import Annotated, Literal
from urllib.parse import quote
from uuid import uuid4

from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from pydantic import BaseModel, ConfigDict, Field

from ..memory import (
    ConversationMessageInput,
    ConversationRecordInput,
    ConversationStore,
    HistoryQuery,
    LifecycleState,
    MemoryActorContext,
    MemoryRecordInput,
    Principal,
    ProjectRecordInput,
    ProjectStore,
)
from ..memory.consent import SensitiveNoteRequest
from ..memory.consolidation import ConsolidationRequest
from ..memory.contracts import (
    MAX_CONTENT_BYTES,
    MEMORY_ID_PATTERN,
    PROJECT_ID_PATTERN,
    canonical_json,
)
from ..memory.conversation_store import MAX_ATTACHMENT_BYTES
from ..memory.integration import ConversationRunner, resolve_binding
from ..memory.retrieval import MemoryQuery, RetrievalLimits, search
from ..memory.store import (
    MemoryConflictError,
    MemoryCorruptionError,
    MemoryDeniedError,
    MemoryDisabledError,
    MemoryNotFoundError,
    MemoryQuotaError,
    MemoryStore,
    MemoryValidationError,
)
from .runtime import ApiRuntime
from .security import error_body

Page = Annotated[int, Query(ge=1, le=50)]
Offset = Annotated[int, Query(ge=0, le=100_000)]
Project = Annotated[str | None, Query(pattern=PROJECT_ID_PATTERN.pattern)]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DisposeResource(StrictModel):
    revision: int = Field(strict=True, ge=1)
    action: Literal["archive", "delete"]


class EditMemory(StrictModel):
    revision: int = Field(strict=True, ge=1)
    record: MemoryRecordInput


class EditMemoryText(StrictModel):
    revision: int = Field(strict=True, ge=1)
    content: str = Field(max_length=MAX_CONTENT_BYTES)


class TransitionMemory(StrictModel):
    revision: int = Field(strict=True, ge=1)
    target: Literal["archive", "forget", "delete"]


class ExportMemory(StrictModel):
    ids: tuple[Annotated[str, Field(pattern=MEMORY_ID_PATTERN.pattern)], ...] = Field(
        min_length=1, max_length=25,
    )


class ReviewedConsolidation(StrictModel):
    request: ConsolidationRequest
    approval_digest: str = Field(pattern=r"^[0-9a-f]{64}$")


class ConversationAppend(StrictModel):
    message: ConversationMessageInput
    idempotency_key: str = Field(min_length=1, max_length=128)


@contextmanager
def _errors():
    try:
        yield
    except (MemoryDeniedError, MemoryNotFoundError, MemoryDisabledError):
        raise HTTPException(404, detail=error_body(404)) from None
    except (MemoryConflictError, MemoryQuotaError):
        raise HTTPException(409, detail=error_body(409)) from None
    except (MemoryValidationError, ValueError):
        raise HTTPException(422, detail=error_body(422)) from None


def _present(record):
    if record is None:
        raise HTTPException(404, detail=error_body(404))
    return record


def register_memory_routes(
    app: FastAPI, rt: ApiRuntime, get_auth: Callable, get_operator: Callable,
) -> None:
    config = rt.server_config
    memories = MemoryStore(
        store=rt.store, enabled=True,
        consolidation_enabled=config.memory_consolidation_enabled,
        sensitive_enabled=config.sensitive_notes_enabled, require_project_opt_in=True,
    )
    projects = ProjectStore(store=rt.store, enabled=True)
    conversations = ConversationStore(store=rt.store, enabled=True)

    runner = ConversationRunner(store=rt.store, project_store=projects,
                                conversation_store=conversations, enabled=True)
    auth_dependency = Depends(get_auth)
    operator_dependency = Depends(get_operator)

    def context(auth=auth_dependency):
        principal = Principal(kind=auth.role, name=auth.principal_name)
        return MemoryActorContext.for_principal(principal,
                                                project_role_fn=projects.membership_oracle())

    def operator(auth=operator_dependency):
        return context(auth)

    memory_actor = Depends(context)
    memory_operator = Depends(operator)

    @app.get("/v1/projects")
    def list_projects(limit: Page = 25, offset: Offset = 0, include_archived: bool = False,
                      ctx=memory_actor):
        with _errors():
            return projects.list(ctx, limit=limit, offset=offset, include_archived=include_archived)

    @app.post("/v1/projects", status_code=201)
    def create_project(body: ProjectRecordInput, ctx=memory_actor):
        with _errors():
            return projects.create(ctx, body)

    @app.get("/v1/projects/{project_id}")
    def get_project(project_id: str, ctx=memory_actor):
        with _errors():
            return _present(projects.get(ctx, project_id))

    @app.post("/v1/projects/{project_id}/disposal")
    def dispose_project(project_id: str, body: DisposeResource, ctx=memory_actor):
        with _errors():
            if body.action == "archive":
                return projects.archive(ctx, project_id, expected_revision=body.revision)
            projects.delete(ctx, project_id, expected_revision=body.revision)
            return {"status": "deleted"}

    @app.get("/v1/conversations")
    def list_conversations(project_id: Project = None, limit: Page = 25, offset: Offset = 0,
                           include_archived: bool = False, ctx=memory_actor):
        with _errors():
            return conversations.list(ctx, project_id=project_id, limit=limit, offset=offset,
                                      include_archived=include_archived)

    @app.post("/v1/conversations", status_code=201)
    def create_conversation(body: ConversationRecordInput, ctx=memory_actor):
        with _errors():
            return conversations.create(ctx, body)

    @app.post("/v1/conversations/{conversation_id}/disposal")
    def dispose_conversation(conversation_id: str, body: DisposeResource, ctx=memory_actor):
        with _errors():
            if body.action == "archive":
                return conversations.archive(ctx, conversation_id, expected_revision=body.revision)
            conversations.delete(ctx, conversation_id, expected_revision=body.revision)
            return {"status": "deleted"}

    @app.get("/v1/conversations/{conversation_id}/attachments")
    def list_attachments(conversation_id: str, ctx=memory_actor):
        with _errors():
            return conversations.list_attachments(ctx, conversation_id)

    @app.post("/v1/conversations/{conversation_id}/attachments", status_code=201)
    async def upload_attachment(
        conversation_id: str, name: Annotated[str, Query(min_length=1, max_length=180)],
        request: Request, ctx=memory_actor,
    ):
        from starlette.concurrency import run_in_threadpool

        if request.headers.get("content-type") != "application/octet-stream":
            raise HTTPException(415, detail=error_body(415))
        data = await request.body()
        if len(data) > min(MAX_ATTACHMENT_BYTES, config.max_response_bytes):
            raise HTTPException(413, detail=error_body(413))
        with _errors():
            return await run_in_threadpool(
                conversations.add_attachment, ctx, conversation_id, name, data,
            )

    @app.get("/v1/conversations/{conversation_id}/attachments/{attachment_id}")
    def download_attachment(conversation_id: str, attachment_id: str, ctx=memory_actor):
        try:
            with _errors():
                name, content = conversations.get_attachment(ctx, conversation_id, attachment_id)
        except MemoryCorruptionError:
            raise HTTPException(404, detail=error_body(404)) from None
        if len(content) > config.max_response_bytes:
            raise HTTPException(413, detail=error_body(413))
        disposition = f"attachment; filename=attachment; filename*=UTF-8''{quote(name, safe='')}"
        return Response(content, media_type="application/octet-stream",
                        headers={"Content-Disposition": disposition})

    @app.delete("/v1/conversations/{conversation_id}/attachments/{attachment_id}", status_code=204)
    def delete_attachment(conversation_id: str, attachment_id: str, ctx=memory_actor):
        with _errors():
            conversations.delete_attachment(ctx, conversation_id, attachment_id)
        return Response(status_code=204)

    @app.get("/v1/conversations/{conversation_id}/messages")
    def history(conversation_id: str, limit: Page = 25,
                after_seq: Annotated[int, Query(ge=0)] = 0, ctx=memory_actor):
        with _errors():
            return conversations.history(ctx, conversation_id,
                                         HistoryQuery(limit=limit, after_seq=after_seq))

    @app.post("/v1/conversations/{conversation_id}/messages", status_code=201)
    def append(conversation_id: str, body: ConversationAppend, ctx=memory_actor):
        with _errors():
            return conversations.append_user_message(
                ctx, conversation_id, body.message, idempotency_key=body.idempotency_key,
            )

    @app.post("/v1/conversations/{conversation_id}/turns", status_code=202)
    def submit_turn(conversation_id: str, body: ConversationAppend, auth=auth_dependency):
        ctx = context(auth)
        with _errors():
            conv = _present(conversations.get(ctx, conversation_id))
            if auth.is_operator or conv.owner != ctx.principal.id or conv.status != "active":
                raise MemoryDeniedError("policy_denied", "turn requires active conversation owner")
        if len(body.message.content) > config.max_task_chars:
            raise HTTPException(
                422, detail=error_body(422, "task exceeds the resource profile limit"),
            )

        payload = canonical_json(["conversation-turn", conversation_id,
                                  body.message.model_dump(mode="json")]).encode()
        key = "turn-" + hashlib.sha256(body.idempotency_key.encode()).hexdigest()
        status, original = rt.claim_submission(
            auth, key, payload, uuid4().hex, conversation=True,
        )
        if status == "conflict":
            raise HTTPException(409, detail=error_body(409))
        assert original is not None

        def execute_turn(run_id, lease_owner, execute, system_prompt, cancel):
            binding = resolve_binding(
                store=rt.store, project_store=projects, conversation_store=conversations,
                run_id=run_id, conversation_id=conversation_id, principal_id=ctx.principal.id,
                supervisor_id=lease_owner, project_id=conv.project_id,
            )
            if binding.lease_owner != lease_owner:
                raise MemoryDeniedError("policy_denied", "conversation worker lease changed")
            return runner.execute_turn(
                binding, body.message, idempotency_key=key, executor=execute,
                system_prompt=system_prompt, cancel=cancel,
            )

        if status == "created" or rt.store.get(original) is None:
            try:
                rt.submit_run(run_id=original, task=body.message.content, agent=None,
                              auth=auth, conversation_turn=execute_turn)
            except RuntimeError:
                raise HTTPException(429, detail=error_body(429, "run queue full")) from None
        return {"run_id": original, "idempotent": status == "replay"}

    @app.get("/v1/memories")
    def list_memory(project_id: Project = None, limit: Page = 10, offset: Offset = 0,
                    ctx=memory_actor):
        with _errors():
            return memories.list(ctx, project_id=project_id, limit=min(limit, 10), offset=offset)

    @app.post("/v1/memories", status_code=201)
    def create_memory(body: MemoryRecordInput, ctx=memory_actor):
        with _errors():
            return memories.create(ctx, body)

    @app.post("/v1/memories/search")
    def search_memory(query: MemoryQuery, project_id: Project = None, ctx=memory_actor):
        with _errors():
            return search(memories, ctx, query, project_id=project_id,
                          limits=RetrievalLimits(max_results=10))

    @app.post("/v1/memories/export")
    def export_memory(body: ExportMemory, ctx=memory_actor):
        with _errors():
            data = memories.export_records(ctx, body.ids)
        if len(data) > config.max_response_bytes:
            raise HTTPException(413, detail=error_body(413))
        return Response(data, media_type="application/json",
                        headers={"Content-Disposition": 'attachment; filename="hive-memory.json"'})

    @app.post("/v1/memories/import", status_code=201)
    async def import_memory(request: Request, project_id: Project = None, ctx=memory_operator):
        from starlette.concurrency import run_in_threadpool

        data = await request.body()
        with _errors():
            ids = await run_in_threadpool(
                memories.import_records, ctx, data, owner=ctx.principal, project_id=project_id,
            )
        return {"memory_ids": ids}

    @app.post("/v1/memories/consolidation/preview")
    def preview(body: ConsolidationRequest, ctx=memory_operator):
        with _errors():
            return {"approval_digest": memories.preview_consolidation(ctx, body)}

    @app.post("/v1/memories/consolidation/apply")
    def consolidate(body: ReviewedConsolidation, ctx=memory_operator):
        with _errors():
            return memories.apply_consolidation(
                ctx, body.request, approved_digest=body.approval_digest,
            )

    @app.post("/v1/memories/sensitive", status_code=201)
    def create_sensitive(body: SensitiveNoteRequest, ctx=memory_actor):
        with _errors():
            return memories.create_sensitive(ctx, body)

    @app.get("/v1/memories/sensitive/{memory_id}")
    def show_sensitive(memory_id: str, ctx=memory_actor):
        with _errors():
            return _present(memories.inspect_sensitive(ctx, memory_id))

    @app.get("/v1/memories/{memory_id}")
    def show_memory(memory_id: str, ctx=memory_actor):
        with _errors():
            return _present(memories.get(ctx, memory_id))

    @app.put("/v1/memories/{memory_id}")
    def edit_memory(memory_id: str, body: EditMemory, ctx=memory_actor):
        with _errors():
            return memories.update(ctx, memory_id, body.record, expected_revision=body.revision)

    @app.patch("/v1/memories/{memory_id}")
    def edit_memory_text(memory_id: str, body: EditMemoryText, ctx=memory_actor):
        with _errors():
            return memories.update_text(ctx, memory_id, body.content,
                                        expected_revision=body.revision)

    @app.post("/v1/memories/{memory_id}/transition")
    def transition_memory(memory_id: str, body: TransitionMemory, ctx=memory_actor):
        target = {
            "archive": LifecycleState.ARCHIVED,
            "forget": LifecycleState.FORGOTTEN,
            "delete": LifecycleState.DELETED,
        }[body.target]
        with _errors():
            record = memories.transition(ctx, memory_id, target, expected_revision=body.revision)
            return {"state": target.value, "revision": record.revision if record else None}
