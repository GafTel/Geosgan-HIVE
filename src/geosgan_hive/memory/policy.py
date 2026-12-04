"""M1 pure deny-by-default memory authorization policy.

Pure Python, no I/O, no database. STRUCTURAL INVARIANT: this policy is
CONTENT-BLIND — it never inspects memory content, so memory content can never
grant tool permissions, authorize mutations, change financial policy or
override system constraints. Permissions come only from (role, principal,
project membership, record ownership) — all trusted runtime inputs.

Roles:
- OPERATOR   — full control (human operator principal).
- CLIENT     — ordinary user client: own records only, own projects only.
- SUPERVISOR — read/search within run scope + suggest; never commits.
- AGENT      — read/search within run scope (retrievable records only) +
               suggest; NEVER commits persistent memory directly.

"global" scope means the caller's OWN global scope — it never implies
cross-project or cross-user access. Project membership is decided by an
injected oracle `project_role_fn(principal_id, project_id) -> role|None`;
without it, project-scoped access is DENIED (deny-by-default).
"""

from __future__ import annotations

from collections.abc import Callable
from enum import StrEnum

from pydantic import BaseModel, ConfigDict

from .contracts import MemoryType, Principal, TrustedMemoryRecord


class Role(StrEnum):
    OPERATOR = "operator"
    CLIENT = "client"
    SUPERVISOR = "supervisor"
    AGENT = "agent"


class MemoryPermission(StrEnum):
    CREATE = "create"
    READ = "read"
    SEARCH = "search"
    SUGGEST = "suggest"
    UPDATE = "update"
    CONSOLIDATE = "consolidate"
    ARCHIVE = "archive"
    FORGET = "forget"
    DELETE = "delete"
    EXPORT = "export"
    IMPORT = "import"


class PolicyDecision(BaseModel):
    """Pure decision: allow + human-readable reason (reason is logged, never
    authoritative)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    allow: bool
    reason: str


#: membership oracle: (principal_id, project_id) -> role string or None
ProjectRoleFn = Callable[[str, str], str | None]

#: permissions that mutate an existing record
_MUTATING = frozenset({
    MemoryPermission.UPDATE,
    MemoryPermission.CONSOLIDATE,
    MemoryPermission.ARCHIVE,
    MemoryPermission.FORGET,
    MemoryPermission.DELETE,
})
#: permissions that read existing records
_READING = frozenset({MemoryPermission.READ, MemoryPermission.SEARCH, MemoryPermission.EXPORT})


def role_for_principal(p: Principal) -> Role:
    """The role a principal kind may exercise. A principal can never claim a
    higher role than its kind maps to."""
    return {
        "operator": Role.OPERATOR,
        "client": Role.CLIENT,
        "user": Role.CLIENT,
        "supervisor": Role.SUPERVISOR,
        "agent": Role.AGENT,
    }[p.kind]


class MemoryPolicy:
    """Deny-by-default. Every path that cannot positively justify an allow
    returns a deny decision."""

    def _project_scope_ok(
        self,
        principal_id: str,
        project_id: str | None,
        project_role_fn: ProjectRoleFn | None,
    ) -> bool:
        if project_id is None or project_id == "global":
            # caller's OWN global scope only — never cross-project/cross-user
            return True
        if project_role_fn is None:
            return False  # no membership oracle -> deny by default
        try:
            return project_role_fn(principal_id, project_id) is not None
        except Exception:
            return False  # fail closed on oracle errors

    def allows(
        self,
        role: Role,
        principal: Principal,
        op: MemoryPermission,
        *,
        record: TrustedMemoryRecord | None = None,
        project_id: str | None = None,
        target_owner: str | None = None,
        in_run_scope: bool = False,
        project_role_fn: ProjectRoleFn | None = None,
        initiator: str | None = None,
    ) -> PolicyDecision:
        deny = lambda why: PolicyDecision(allow=False, reason=why)  # noqa: E731
        allow = lambda why: PolicyDecision(allow=True, reason=why)  # noqa: E731

        if not isinstance(principal, Principal):
            return deny("principal must be a validated Principal")
        if not isinstance(op, MemoryPermission):
            return deny("unknown operation")
        if not isinstance(role, Role):
            return deny("unknown role")
        # anti-confusion: a principal cannot claim a role above its kind
        if role != role_for_principal(principal):
            return deny("role does not match principal kind")

        # effective target identity / scope of the operation: when a record
        # object is present, ITS project governs — an explicit scope argument
        # can never widen access to a record outside that scope
        eff_owner = record.owner if record is not None else target_owner
        eff_project = record.project_id if record is not None else project_id

        # OPERATOR: full control. Still content-blind; nothing is derived from
        # memory content.
        if role is Role.OPERATOR:
            return allow("operator role")

        # consolidation and import are operator-only (M1) for every
        # non-operator role, even on the caller's own records
        if op in (MemoryPermission.CONSOLIDATE, MemoryPermission.IMPORT):
            return deny(f"{op.value} is operator-only in M1")

        # Procedural memories are operator-only and NON-EXECUTABLE: no
        # non-operator role may read, mutate or export them.
        if record is not None and record.memory_type is MemoryType.PROCEDURAL:
            return deny("procedural memories are operator-only")

        if role is Role.AGENT:
            if op in (MemoryPermission.READ, MemoryPermission.SEARCH):
                if not in_run_scope:
                    return deny("agent read/search only within an active run scope")
                if record is not None and not record.retrievable:
                    return deny("record is not retrieval-eligible")
                # M5-A4: the run's authorized project is defined by the
                # INITIATING user principal's membership, never by the agent
                # identity itself (an agent is not a project member)
                scope_pid = initiator if (in_run_scope and initiator) else principal.id
                if not self._project_scope_ok(scope_pid, eff_project, project_role_fn):
                    return deny("agent outside permitted project scope")
                return allow("agent scoped read")
            if op is MemoryPermission.SUGGEST:
                return allow("agent may suggest memories (never commit)")
            return deny("agents must not directly commit persistent memory")

        if role is Role.SUPERVISOR:
            if op in (MemoryPermission.READ, MemoryPermission.SEARCH):
                if not in_run_scope:
                    return deny("supervisor read/search only within an active run scope")
                if record is not None and not record.retrievable:
                    return deny("record is not retrieval-eligible")
                scope_pid = initiator if (in_run_scope and initiator) else principal.id
                if not self._project_scope_ok(scope_pid, eff_project, project_role_fn):
                    return deny("supervisor outside permitted project scope")
                return allow("supervisor scoped read")
            if op is MemoryPermission.SUGGEST:
                return allow("supervisor may suggest memories (never commit)")
            return deny("supervisor may only read/search/suggest")

        if role is Role.CLIENT:
            # CREATE/SUGGEST: owner is always minted as the caller itself, so
            # only the project scope must be permitted.
            if op in (MemoryPermission.CREATE, MemoryPermission.SUGGEST):
                if not self._project_scope_ok(principal.id, eff_project, project_role_fn):
                    return deny("client not a member of the target project")
                return allow("client may create/suggest in own scope")
            if op is MemoryPermission.SEARCH:
                # unscoped search is OWNER-scoped by the retrieval layer
                # (M2+ pre-filter); "global" never means cross-project.
                if not self._project_scope_ok(principal.id, eff_project, project_role_fn):
                    return deny("client not a member of the search project")
                return allow("client search in own scope (owner pre-filtered)")
            if op in _MUTATING or op in _READING:
                if eff_owner is None:
                    return deny("operation requires a target record")
                if eff_owner != principal.id:
                    return deny("cross-identity access denied (own records only)")
                if not self._project_scope_ok(principal.id, eff_project, project_role_fn):
                    return deny("client not a member of the record's project")
                if op is MemoryPermission.EXPORT and record is not None \
                        and not record.retrievable:
                    return deny("record is not export-eligible")
                return allow("client op on own record")
        return deny("deny by default")
