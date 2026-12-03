"""M2-A trusted actor context.

Durable memory authorization must NOT rely on caller-supplied role, ownership,
membership or run-scope flags. `MemoryActorContext` is the ONLY identity object
the repository accepts, and it can only be built through `for_principal()`:

- the role is DERIVED from the principal kind (never caller-supplied),
- run scope is derived from a trusted run_id (present or not),
- project membership comes from an injected trusted oracle,
- ownership is always derived from the principal (records are minted with
  owner=principal.id).

Honest boundary: constructing this context is a TRUSTED-PROCESS operation (same
boundary as ToolExecutionContext). `model_validate`/`model_construct` are
refused so untrusted data (API JSON, model output) cannot fabricate a context;
arbitrary trusted Python code could always build one — no constructor-level
isolation from trusted code is claimed.
"""

from __future__ import annotations

import contextvars
from typing import Any

from pydantic import BaseModel, ConfigDict

from .contracts import (
    PRINCIPAL_ID_PATTERN,
    PROJECT_ID_PATTERN,
    MemoryContractError,
    Principal,
)
from .policy import ProjectRoleFn, Role, role_for_principal

#: True only inside for_principal() — the sole trusted constructor
_CTX_OK: contextvars.ContextVar[bool] = contextvars.ContextVar("_ctx_ok", default=False)


class MemoryActorContext(BaseModel):
    """Trusted authorization context for one memory operation."""

    model_config = ConfigDict(extra="forbid", frozen=True, arbitrary_types_allowed=True)

    principal: Principal
    run_id: str | None = None
    #: trusted authorized project of the run (None = no project scope)
    project_id: str | None = None
    #: M4B-A2: for agent/supervisor contexts, the INITIATING user principal —
    #: an agent identity alone must never determine access to user memories
    initiator: str | None = None
    project_role_fn: ProjectRoleFn | None = None

    def __init__(self, **data: Any) -> None:
        if not _CTX_OK.get():
            raise MemoryContractError(
                "MemoryActorContext cannot be constructed directly; "
                "use MemoryActorContext.for_principal() in trusted runtime code"
            )
        super().__init__(**data)

    @property
    def role(self) -> Role:
        """Derived, never caller-supplied."""
        return role_for_principal(self.principal)

    @property
    def in_run_scope(self) -> bool:
        if self.run_id is None:
            return False
        if self.principal.kind in ("agent", "supervisor"):
            return self.initiator is not None
        return True

    @classmethod
    def for_principal(
        cls,
        principal: Principal,
        *,
        run_id: str | None = None,
        project_id: str | None = None,
        initiator: str | None = None,
        project_role_fn: ProjectRoleFn | None = None,
    ) -> MemoryActorContext:
        """The ONLY constructor. Callers in trusted runtime code only.
        `project_id` is the trusted authorized project of the run — agent and
        supervisor retrieval is bound to it (never to global cross-user memory)."""
        if not isinstance(principal, Principal):
            raise MemoryContractError("principal must be a validated Principal")
        if run_id is not None and (not isinstance(run_id, str) or not run_id):
            raise MemoryContractError("run_id must be a non-empty string or None")
        if project_id is not None and not PROJECT_ID_PATTERN.match(project_id):
            raise MemoryContractError("project_id must match proj_<hex> or 'global'")
        if principal.kind in ("agent", "supervisor"):
            # M4B-A2: run scope for an agent requires the initiating user
            # principal — the agent identity alone is not authorization
            if run_id is not None and initiator is None:
                raise MemoryContractError(
                    "agent/supervisor run scope requires the initiating user principal")
            if initiator is not None and not PRINCIPAL_ID_PATTERN.match(initiator):
                raise MemoryContractError("invalid initiator principal id")
        token = _CTX_OK.set(True)
        try:
            return cls(principal=principal, run_id=run_id, project_id=project_id,
                       initiator=initiator, project_role_fn=project_role_fn)
        finally:
            _CTX_OK.reset(token)

    @classmethod
    def model_validate(cls, obj: Any, **kw: Any) -> MemoryActorContext:
        raise MemoryContractError(
            "MemoryActorContext cannot be deserialized from untrusted data; "
            "use MemoryActorContext.for_principal() in trusted runtime code"
        )

    @classmethod
    def model_validate_json(cls, data: str | bytes, **kw: Any) -> MemoryActorContext:
        raise MemoryContractError(
            "MemoryActorContext cannot be deserialized from untrusted JSON; "
            "use MemoryActorContext.for_principal() in trusted runtime code"
        )

    @classmethod
    def model_construct(cls, *args: Any, **kw: Any) -> MemoryActorContext:
        raise MemoryContractError(
            "MemoryActorContext cannot be constructed unvalidated; "
            "use MemoryActorContext.for_principal() in trusted runtime code"
        )
