from __future__ import annotations

import copy
import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from .checkpoints import PersistMode
from .cloud_profiles import CloudProfile
from .errors import ConfigError, HiveError
from .fallback import FallbackMode, FallbackPolicy
from .mcp_config import McpConfig
from .providers import parse_model
from .routing import RoutingPolicy
from .run_context import CollaborationPolicy
from .tool_spec import ToolBudgets

#: Core roles of the HIVE. The default config defines exactly these five.
CORE_ROLES = ("supervisor", "researcher", "developer", "analyst", "reviewer")


class Permissions(BaseModel):
    """Least privilege by default: NO tools and NO delegation unless explicit."""

    allow_tools: bool = False
    allowed_tools: list[str] = Field(default_factory=list)
    allow_delegation: bool = False
    allowed_agents: list[str] = Field(default_factory=list)  # empty = no targets


class Limits(BaseModel):
    """Per-agent execution limits.

    `max_cost_usd_per_run` is a soft budget: it is only enforced while costs are
    reliably known (cost_usd is None for unknown/local models, in which case no
    budget claim is made).
    """

    max_tool_steps: int = Field(default=5, ge=0)
    max_calls_per_run: int = Field(default=50, ge=1)
    timeout_seconds: float = Field(default=60.0, gt=0)
    max_tokens: int | None = Field(default=None, ge=1)
    max_cost_usd_per_run: float | None = Field(default=None, ge=0)


class AgentSpec(BaseModel):
    """Pydantic-validated configuration of one specialist agent."""

    name: str = Field(pattern=r"^[a-z][a-z0-9_-]*$")
    description: str
    system_prompt: str
    model: str  # '<provider>/<model>', e.g. 'mistral/mistral-large-latest'
    selectable_models: tuple[str, ...] = ()  # opt-in for API/UI run submissions
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    permissions: Permissions = Field(default_factory=Permissions)
    limits: Limits = Field(default_factory=Limits)
    # None = inherit the global `fallback` block; an explicit block (even mode=off)
    # overrides it for this agent. Fallback is opt-in: OFF by default.
    fallback: FallbackPolicy | None = None

    @field_validator("model")
    @classmethod
    def _validate_model(cls, value: str) -> str:
        try:
            parse_model(value)
        except HiveError as exc:
            raise ValueError(str(exc)) from exc
        return value


class SupervisorSpec(AgentSpec):
    max_steps: int = Field(default=8, ge=1)


class CheckpointConfig(BaseModel):
    """Durable checkpoint store (SQLite, stdlib only). No credentials are ever stored.

    `persist_mode=metadata_only` stores state/counters/completed-step metadata but
    NOT the transcript (no durable-resume claim); `resumable` additionally stores
    the transcript in plaintext SQLite (protect the file locally; no encryption at
    rest is claimed). Durable resume requires `resumable`.
    """

    path: str = ".geosgan_hive/checkpoints.db"
    persist_mode: PersistMode = PersistMode.METADATA_ONLY
    lease_ttl_seconds: float = Field(default=60.0, gt=0)
    worker_poll_seconds: float = Field(default=5.0, ge=1.0)  # recovery worker cadence

    @field_validator("path")
    @classmethod
    def _validate_path(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("checkpoint.path must be non-empty")
        return value


class ApprovalConfig(BaseModel):
    """Human-approval policy for sensitive tool actions (CLI-only in Phase 3)."""

    expiry_seconds: float = Field(default=600.0, gt=0)
    preview_bytes: int = Field(default=2_000, ge=1)  # bounded preview shown to the operator


class ToolsConfig(BaseModel):
    """Tool Engine configuration (Phase 3).

    Distinguishes ABSENT configuration (HiveConfig.tools is None -> legacy mode:
    previously authorized built-in tools keep working) from an EXPLICIT block
    (enabled defaults to [] -> deny ALL tools unless listed). New capabilities are
    disabled by default. No credentials ever live here.
    """

    enabled: list[str] = Field(default_factory=list)  # empty = deny all tools
    workspace_root: str = "workspace"  # file tools are sandboxed to this root
    allow_write: bool = False  # fs_write/fs_update additionally need this + approval
    #: extensions fs_write/fs_update may create/modify (bounded plaintext docs)
    write_extensions: list[str] = Field(default_factory=lambda: [".txt", ".md"])
    budgets: ToolBudgets = Field(default_factory=ToolBudgets)
    approval: ApprovalConfig = Field(default_factory=ApprovalConfig)
    #: name patterns file tools must never expose (credential files, checkpoint DBs)
    deny_name_patterns: list[str] = Field(
        default_factory=lambda: [".env", ".env.*", "*.db", "*.db-wal", "*.db-shm", ".git"]
    )

    @field_validator("enabled")
    @classmethod
    def _validate_enabled(cls, value: list[str]) -> list[str]:
        for name in value:
            if not re.fullmatch(r"[a-z][a-z0-9_]*", name):
                raise ValueError(f"invalid tool name {name!r}")
        return value

    @field_validator("write_extensions")
    @classmethod
    def _validate_write_extensions(cls, value: list[str]) -> list[str]:
        for ext in value:
            if not re.fullmatch(r"\.[a-z0-9]+", ext, re.IGNORECASE):
                raise ValueError(f"invalid write extension {ext!r} (expected e.g. '.txt')")
        return [e.lower() for e in value]


class CloudConfig(BaseModel):
    """Phase 4 cloud profile configuration (optional; absent = legacy behavior).

    zero_cost=true is FAIL-CLOSED: only models with a free_tier_verified profile
    and current operator attestation may receive live dispatches, and
    max_spend_usd must be strictly 0. Profiles never contain credentials
    (extra='forbid') or raw account ids (label + sha256 fingerprint only).
    """

    model_config = ConfigDict(extra="forbid")

    zero_cost: bool = False
    max_spend_usd: float | None = Field(default=None, ge=0)  # None = no cap
    profiles: list[CloudProfile] = Field(default_factory=list)
    allowed_providers: list[str] | None = None  # None = all registered providers
    #: explicit operator switch for trusted evidence/credential-account binding.
    #: Default False: production live dispatch stays BLOCKED until trusted
    #: billing verification is actually implemented (attestation alone is a
    #: claim, not evidence).
    trusted_evidence_binding: bool = False
    #: Phase 5 A4: wire the durable cloud-evidence vault (schema v12) so cloud
    #: live dispatch additionally requires provider_enforced vault evidence.
    #: Default False (vault not consulted). Evidence import never activates
    #: anything by itself; Groq/OpenRouter stay blocked in v0.7.0.
    evidence_vault: bool = False

    @model_validator(mode="after")
    def _zero_cost_spend_rule(self) -> CloudConfig:
        if self.zero_cost and self.max_spend_usd != 0.0:
            # None means "unlimited" — never allowed in zero-cost mode
            raise ValueError(
                "zero-cost mode requires max_spend_usd to be exactly 0.0 "
                "(None/unlimited is not allowed; no paid spending)"
            )
        return self


# ---------------------------------------------------------------------------
# Phase 5 (A5/A6): public API transport + outbound authorization config
# ---------------------------------------------------------------------------

_LOOPBACK_NAMES = ("localhost", "127.0.0.1", "::1")


def _host_is_loopback_or_literal_private(host: str) -> bool:
    import ipaddress
    h = host[1:-1] if host.startswith("[") and host.endswith("]") else host
    if h.lower() in _LOOPBACK_NAMES:
        return True
    try:
        return not ipaddress.ip_address(h).is_global
    except ValueError:
        return False


class ApiEndpointConfig(BaseModel):
    """One allowlisted public API endpoint. Production rules: HTTPS only, no
    loopback/private literal hosts (test fixtures bypass this at the transport
    layer, never through this config)."""

    model_config = ConfigDict(extra="forbid")

    endpoint_id: str = Field(pattern=r"^[a-z0-9][a-z0-9_.-]{0,63}$")
    scheme: str = "https"
    host: str = Field(min_length=1, max_length=253)
    port: int | None = Field(default=None, ge=1, le=65535)
    path_prefixes: list[str] = Field(min_length=1)
    methods: list[str] = Field(min_length=1)
    headers: dict[str, str] = Field(default_factory=dict)
    extra_header_keys: list[str] = Field(default_factory=list)
    auth_env: str | None = Field(default=None, pattern=r"^[A-Z][A-Z0-9_]{0,63}$")

    @field_validator("scheme")
    @classmethod
    def _https_only(cls, v: str) -> str:
        if v != "https":
            raise ValueError("public API endpoints require https (no plain http in config)")
        return v

    @field_validator("host")
    @classmethod
    def _no_loopback(cls, v: str) -> str:
        if _host_is_loopback_or_literal_private(v):
            raise ValueError(
                f"host {v!r} is loopback/private: rejected in production API config "
                "(offline test servers are configured at the transport layer only)"
            )
        return v

    @field_validator("methods")
    @classmethod
    def _methods_ok(cls, v: list[str]) -> list[str]:
        out = [m.upper() for m in v]
        for m in out:
            if m not in ("GET", "HEAD", "POST", "PUT", "DELETE", "PATCH"):
                raise ValueError(f"method {m!r} not allowed")
        return out


class ApiProviderConfig(BaseModel):
    """One public API provider. External access is DISABLED unless listed in
    ApiConfig.enabled AND its outbound policy allows.

    `billing` is an OPERATOR ATTESTATION, not independently verified billing
    evidence: the operator declares that the provider cannot charge for the
    configured operations. Unknown/unattested billing exposure is rejected
    (fail closed). Independently verified billing evidence (provider-enforced
    hard limits, attested no-overage policies) is future A4 work. Local
    request/byte budgets (ApiBudgets) limit HIVE-side usage only and can NEVER
    guarantee zero provider-side charges."""

    model_config = ConfigDict(extra="forbid")

    provider: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{0,31}$")
    #: operator-attested no-charge class; must be public_api_no_charge | local_inference.
    #: validate_default=True: the fail-closed "unknown" default is validated too
    #: (pydantic otherwise skips validators on defaults -> fail open).
    billing: str = Field(default="unknown", validate_default=True)
    outbound_policy: str = "disabled"  # disabled | approval_required | authorized
    allowed_operations: list[str] = Field(default_factory=list)  # for authorized
    non_commercial_attestation: bool = False  # required for open-meteo
    #: Crossref polite pool (optional contact address, never a credential)
    polite_mailto: str | None = Field(
        default=None,
        pattern=r"^[^@\s]{1,100}@[^@\s]{1,100}\.[^@\s]{1,20}$")
    #: SearXNG: must be explicitly authorized by the operator (default false);
    #: even then no SearXNG tool is registered in v0.7.0 (see api_adapters)
    searxng_instance_authorized: bool = False
    endpoints: list[ApiEndpointConfig] = Field(min_length=1)

    @field_validator("billing")
    @classmethod
    def _billing_attested_no_charge(cls, v: str) -> str:
        if v not in ("public_api_no_charge", "local_inference"):
            raise ValueError(
                f"billing {v!r} is not an operator-attested no-charge class — unknown "
                "billing exposure is rejected (fail closed); attestation alone is not "
                "verified evidence"
            )
        return v

    @field_validator("outbound_policy")
    @classmethod
    def _policy_ok(cls, v: str) -> str:
        if v not in ("disabled", "approval_required", "authorized"):
            raise ValueError(f"unknown outbound_policy {v!r}")
        return v

    @model_validator(mode="after")
    def _attestation(self) -> ApiProviderConfig:
        if self.provider == "openmeteo" and not self.non_commercial_attestation:
            raise ValueError(
                "open-meteo free tier is NON-COMMERCIAL only: non_commercial_attestation "
                "must be explicitly set true by the authorized operator (default false)"
            )
        if self.outbound_policy == "authorized" and not self.allowed_operations:
            raise ValueError("authorized policy requires an explicit allowed_operations list")
        if self.provider == "searxng" and not self.searxng_instance_authorized:
            raise ValueError(
                "searxng requires searxng_instance_authorized=true set explicitly by the "
                "operator (self-hosted or operator-authorized instance only); in v0.7.0 "
                "no SearXNG tool is registered anyway — see api_adapters.SEARNXNG_PREREQUISITE"
            )
        return self


class WebEndpointPolicy(BaseModel):
    """W3: one operator-configured web-retrieval endpoint policy. Narrows an
    allowlisted `web` API endpoint (scheme/host/port/methods) to tightly scoped
    path prefixes, query parameter NAMES and bounded content/extraction sizes.
    A model-supplied URL is accepted ONLY if it canonicalizes exactly under
    this policy. Disabled unless the `web` provider is enabled in ApiConfig."""

    model_config = ConfigDict(extra="forbid")

    endpoint_id: str = Field(pattern=r"^[a-z0-9][a-z0-9_.-]{0,63}$")
    #: segment-aware prefixes; must each fall under the endpoint's path_prefixes
    allowed_path_prefixes: list[str] = Field(min_length=1)
    #: allowed query parameter NAMES (values are bounded, never credentials)
    allowed_query_params: list[str] = Field(default_factory=list)
    max_query_value_chars: int = Field(default=256, ge=1, le=4096)
    #: allowed response base content types (e.g. "text/html")
    allowed_content_types: list[str] = Field(default_factory=lambda: ["text/html"])
    max_response_bytes: int = Field(default=2 << 20, ge=1, le=10 << 20)
    max_extract_chars: int = Field(default=20_000, ge=100, le=200_000)
    max_html_tags: int = Field(default=5_000, ge=10, le=100_000)
    extraction_deadline_seconds: float = Field(default=10.0, gt=0, le=60)
    #: register successful retrievals in the W2 source registry (default true)
    register_sources: bool = True

    @field_validator("allowed_path_prefixes")
    @classmethod
    def _prefixes_ok(cls, v: list[str]) -> list[str]:
        out = []
        for p in v:
            if not p.startswith("/") or ".." in p or "%" in p or "\\" in p \
                    or any(ord(c) < 0x20 or ord(c) == 0x7F for c in p):
                raise ValueError(f"invalid web path prefix {p!r}")
            out.append(p.rstrip("/") or "/")
        return out

    @field_validator("allowed_query_params")
    @classmethod
    def _qparams_ok(cls, v: list[str]) -> list[str]:
        for q in v:
            if not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", q):
                raise ValueError(f"invalid query param name {q!r}")
        return sorted(set(v))

    @field_validator("allowed_content_types")
    @classmethod
    def _ctypes_ok(cls, v: list[str]) -> list[str]:
        ctype = r"[a-z0-9][a-z0-9!#$&^_.+-]{0,63}/[a-z0-9][a-z0-9!#$&^_.+-]{0,63}"
        for c in v:
            if not re.fullmatch(ctype, c):
                raise ValueError(f"invalid content type {c!r}")
        return sorted(set(v))


def _prefix_within(prefix: str, allowed: list[str]) -> bool:
    """Segment-aware: `prefix` must equal or be under one of `allowed`."""
    p = prefix.rstrip("/") or "/"
    for a in allowed:
        aa = a.rstrip("/") or "/"
        if aa == "/":
            return True
        if p == aa or p.startswith(aa + "/"):
            return True
    return False


class ApiBudgets(BaseModel):
    """Durable per-run / per-provider / per-endpoint request+byte budgets,
    enforced via atomic v9 reservations before every physical HTTP request."""

    model_config = ConfigDict(extra="forbid")

    per_run_requests: int = Field(default=50, ge=1)
    per_run_bytes: int = Field(default=5 * 1024 * 1024, ge=1)
    per_provider_requests: int = Field(default=200, ge=1)
    per_provider_bytes: int = Field(default=20 * 1024 * 1024, ge=1)
    per_endpoint_requests: int = Field(default=100, ge=1)
    per_endpoint_bytes: int = Field(default=10 * 1024 * 1024, ge=1)


class ApiConfig(BaseModel):
    """Phase 5 public-API configuration. Default state: everything DISABLED."""

    model_config = ConfigDict(extra="forbid")

    enabled: list[str] = Field(default_factory=list)  # provider ids; empty = all disabled
    providers: list[ApiProviderConfig] = Field(default_factory=list)
    budgets: ApiBudgets = Field(default_factory=ApiBudgets)
    user_agent: str = Field(
        default="GEOSGAN-HIVE/0.9.0 (https://github.com/GafTel/Geosgan-HIVE)",
        pattern=r"^[A-Za-z0-9][A-Za-z0-9 ./()_+:-]{3,127}$",
        validate_default=True,
    )
    max_wire_bytes_per_request: int = Field(default=10 * 1024 * 1024, ge=1)
    #: W3 web-retrieval endpoint policies (each must reference an endpoint of the
    #: enabled `web` provider); empty = web retrieval disabled
    web_endpoints: list[WebEndpointPolicy] = Field(default_factory=list)

    @model_validator(mode="after")
    def _consistent(self) -> ApiConfig:
        ids = [p.provider for p in self.providers]
        if len(set(ids)) != len(ids):
            raise ValueError(f"duplicate API provider ids: {sorted(ids)}")
        known = set(ids)
        unknown = [p for p in self.enabled if p not in known]
        if unknown:
            raise ValueError(f"enabled providers not defined: {unknown}")
        ep_ids = [e.endpoint_id for p in self.providers for e in p.endpoints]
        if len(set(ep_ids)) != len(ep_ids):
            raise ValueError(f"duplicate endpoint ids: {sorted(ep_ids)}")
        # W3: web policies must reference a `web` provider endpoint and their
        # path prefixes must stay within that endpoint's allowlisted prefixes
        web_eps = {e.endpoint_id: e for p in self.providers if p.provider == "web"
                   for e in p.endpoints}
        seen_web = set()
        for pol in self.web_endpoints:
            if pol.endpoint_id in seen_web:
                raise ValueError(f"duplicate web policy for endpoint {pol.endpoint_id!r}")
            seen_web.add(pol.endpoint_id)
            ep = web_eps.get(pol.endpoint_id)
            if ep is None:
                raise ValueError(
                    f"web policy endpoint {pol.endpoint_id!r} is not an endpoint of a "
                    "'web' provider — fail closed")
            for pfx in pol.allowed_path_prefixes:
                if not _prefix_within(pfx, list(ep.path_prefixes)):
                    raise ValueError(
                        f"web policy prefix {pfx!r} is not within endpoint "
                        f"{pol.endpoint_id!r} prefixes {ep.path_prefixes}")
        return self


class DocumentsConfig(BaseModel):
    """W4 (v0.8.0): local document reading. DISABLED BY DEFAULT (enabled=false).
    All limits are operator maxima: model/tool arguments are CLAMPED to them,
    never raised. PDF/DOCX/XLSX parse only inside the POSIX parser worker."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    allowed_formats: list[str] = Field(default_factory=lambda: [
        "pdf", "docx", "xlsx", "csv", "json", "txt", "md", "html"])
    max_input_bytes: int = Field(default=10 << 20, ge=1, le=100 << 20)
    max_extract_chars: int = Field(default=20_000, ge=100, le=200_000)
    max_pdf_pages: int = Field(default=50, ge=1, le=500)
    max_docx_blocks: int = Field(default=2_000, ge=10, le=20_000)
    max_xlsx_sheets: int = Field(default=10, ge=1, le=50)
    max_xlsx_cells: int = Field(default=20_000, ge=10, le=200_000)
    max_csv_rows: int = Field(default=5_000, ge=1, le=100_000)
    max_csv_field_bytes: int = Field(default=100_000, ge=1, le=1 << 20)
    max_json_depth: int = Field(default=32, ge=1, le=128)
    worker_max_workers: int = Field(default=2, ge=1, le=8)
    worker_max_pending: int = Field(default=4, ge=1, le=16)
    worker_op_timeout_seconds: float = Field(default=30.0, gt=0, le=300)
    worker_max_memory_bytes: int = Field(default=512 << 20, ge=16 << 20, le=4 << 30)
    #: register successful parses as W2 sources (lease-fenced, metadata-only)
    register_sources: bool = True
    #: W5 residual: staging lifecycle bounds (staged artifacts hold SENSITIVE
    #: bytes in .hive-staging/, 0700 dir / 0600 files, never in SQLite, and are
    #: denied to agent-facing file tools). Swept by age; active approvals protected.
    staging_max_files: int = Field(default=32, ge=1, le=256)
    staging_max_bytes: int = Field(default=64 << 20, ge=1, le=1 << 30)
    staging_max_age_seconds: float = Field(default=3600.0, gt=0, le=86_400.0)

    @field_validator("allowed_formats")
    @classmethod
    def _formats_ok(cls, v: list[str]) -> list[str]:
        from .documents import SUPPORTED_FORMATS

        bad = [f for f in v if f not in SUPPORTED_FORMATS]
        if bad:
            raise ValueError(f"unsupported document formats: {bad}")
        return sorted(set(v))


class HiveConfig(BaseModel):
    """Whole team configuration: one supervisor plus the specialist agents."""

    supervisor: SupervisorSpec
    agents: list[AgentSpec] = Field(min_length=1)
    collaboration: CollaborationPolicy = Field(default_factory=CollaborationPolicy)
    fallback: FallbackPolicy = Field(default_factory=FallbackPolicy)  # global default: OFF
    checkpoint: CheckpointConfig | None = None  # required for WAIT/HYBRID modes
    tools: ToolsConfig | None = None  # None = legacy built-in tools only; block = explicit
    cloud: CloudConfig | None = None  # Phase 4: None = legacy cost_tier semantics
    apis: ApiConfig | None = None  # Phase 5 (A5/A6): None = all external APIs DISABLED
    #: Phase 5 A3: informational provider catalog path (None = router works without
    #: catalog and then fails closed on catalog-dependent checks)
    catalog_path: str | None = None
    #: Phase 5 A3: intelligent routing policy (None = fixed configured models only;
    #: automatic routing is OFF unless explicitly configured here)
    routing: RoutingPolicy | None = None
    #: Phase 6 W4: local document reading (None or enabled=false = fully disabled)
    documents: DocumentsConfig | None = None
    #: v0.9.0 M1: MCP registry (configuration-only; None or enabled=false = fully
    #: disabled). Servers are individually disabled by default; remote transports
    #: must reference an enabled HTTPS API endpoint (validated below).
    mcp: McpConfig | None = None

    @model_validator(mode="after")
    def _check_names(self) -> HiveConfig:
        names = [a.name for a in self.agents]
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate agent names: {sorted(names)}")
        if self.supervisor.name in names:
            raise ValueError(
                f"supervisor name {self.supervisor.name!r} collides with an agent name"
            )
        known = set(names)
        for spec in self.agents:
            unknown = [t for t in spec.permissions.allowed_agents if t not in known]
            if unknown:
                raise ValueError(
                    f"agent '{spec.name}' may delegate to unknown agents: {unknown}"
                )
        # incompatible configurations are rejected at load time, never silently fixed
        if self.fallback.mode in (FallbackMode.WAIT, FallbackMode.HYBRID):
            if self.checkpoint is None:
                raise ValueError(
                    f"fallback mode {self.fallback.mode.value!r} suspends runs and therefore "
                    "requires a checkpoint store: set a 'checkpoint:' block in the config "
                    "(durable resume additionally requires checkpoint.persist_mode=resumable)"
                )
        # Phase 4: cloud.zero_cost=true is fail-closed at config level — it must never
        # silently run in legacy mode, so a durable (non-:memory:) checkpoint store is
        # mandatory for the shared quota engine
        if self.cloud is not None and self.cloud.zero_cost:
            if self.checkpoint is None:
                raise ValueError(
                    "cloud.zero_cost=true requires a 'checkpoint:' block: the durable "
                    "shared quota store is mandatory in zero-cost mode (refusing to run "
                    "in legacy mode)"
                )
            if self.checkpoint.path == ":memory:":
                raise ValueError(
                    "cloud.zero_cost=true requires a persistent checkpoint.path "
                    "(':memory:' is not durable and is rejected in zero-cost mode)"
                )
        # v0.9.0 M1: remote MCP transports must reference an operator-allowlisted
        # HTTPS endpoint of an ENABLED api provider — fail closed at load time
        if self.mcp is not None:
            enabled_eps = {e.endpoint_id for p in (self.apis.providers if self.apis else [])
                           if p.provider in (self.apis.enabled if self.apis else [])
                           for e in p.endpoints}
            for srv in self.mcp.servers:
                t = srv.transport
                if t.kind == "streamable_http":
                    if self.apis is None:
                        raise ValueError(
                            f"MCP server {srv.server_id!r} uses streamable_http but no "
                            "'apis:' block is configured — remote MCP stays disabled")
                    if t.endpoint_id not in enabled_eps:
                        raise ValueError(
                            f"MCP server {srv.server_id!r} references endpoint "
                            f"{t.endpoint_id!r} which is not an endpoint of an ENABLED "
                            "api provider — fail closed")
        return self

    def agent(self, name: str) -> AgentSpec:
        for spec in self.agents:
            if spec.name == name:
                return spec
        raise ConfigError(f"no agent named {name!r} in config")


#: Scalar fields that can be overridden via env vars (nested models stay YAML-only).
_AGENT_FIELDS = ("name", "description", "system_prompt", "model", "temperature")
_SUPERVISOR_FIELDS = _AGENT_FIELDS + ("max_steps",)
_COLLABORATION_FIELDS = tuple(CollaborationPolicy.model_fields)
_FALLBACK_FIELDS = tuple(FallbackPolicy.model_fields)
_CHECKPOINT_FIELDS = tuple(CheckpointConfig.model_fields)
#: List-valued fields arrive as comma-separated env strings and are split pre-validation.
_LIST_FIELDS = {"fallback_models", "allowed_providers", "allowed_fallback_providers"}
#: Per-agent fallback overrides (Phase 2.5): HIVE_AGENT_<NAME>_FALLBACK_MODE and
#: HIVE_AGENT_<NAME>_FALLBACK_MODELS (comma-separated) -> agent fallback block
_AGENT_FALLBACK_ENV = (("MODE", "mode"), ("MODELS", "fallback_models"))



def apply_env_overrides(data: dict[str, Any], environ: Mapping[str, str]) -> dict[str, Any]:
    """Apply explicit environment-variable overrides to a raw YAML dict.

    - `HIVE_SUPERVISOR_<FIELD>` overrides a supervisor field (e.g. HIVE_SUPERVISOR_MODEL)
    - `HIVE_AGENT_<NAME>_<FIELD>` overrides an agent field (e.g. HIVE_AGENT_DEVELOPER_MODEL)
    - Phase 2.5: `HIVE_FALLBACK_<FIELD>` (global fallback block),
      `HIVE_CHECKPOINT_<FIELD>` (checkpoint block; only applied when at least one
      HIVE_CHECKPOINT_* var is set), and per-agent `HIVE_AGENT_<NAME>_FALLBACK_MODE` /
      `HIVE_AGENT_<NAME>_FALLBACK_MODELS` (comma-separated)

    Overrides apply even when the field is absent from the YAML (pydantic
    defaults fill it); values are strings and pydantic coerces them on final
    validation (list fields are split on commas first). API keys are never read
    from YAML: they come from the provider env vars at call time.
    """
    data = copy.deepcopy(data)
    sections: list[tuple[str, tuple[str, ...], dict[str, Any]]] = []
    supervisor = data.get("supervisor")
    if isinstance(supervisor, dict):
        sections.append(("HIVE_SUPERVISOR", _SUPERVISOR_FIELDS, supervisor))
    agents = data.get("agents")
    agent_prefixes: list[tuple[str, dict[str, Any]]] = []
    if isinstance(agents, list):
        for agent in agents:
            if isinstance(agent, dict) and isinstance(agent.get("name"), str):
                prefix = "HIVE_AGENT_" + agent["name"].upper().replace("-", "_")
                sections.append((prefix, _AGENT_FIELDS, agent))
                agent_prefixes.append((prefix, agent))
    # always present so HIVE_COLLABORATION_* overrides apply even without a YAML block
    collaboration = data.setdefault("collaboration", {})
    if isinstance(collaboration, dict):
        sections.append(("HIVE_COLLABORATION", _COLLABORATION_FIELDS, collaboration))
    # Phase 2.5 global blocks
    fallback = data.setdefault("fallback", {})
    if isinstance(fallback, dict):
        sections.append(("HIVE_FALLBACK", _FALLBACK_FIELDS, fallback))
    if any(k.startswith("HIVE_CHECKPOINT_") for k in environ):
        checkpoint = data.setdefault("checkpoint", {})
        if isinstance(checkpoint, dict):
            sections.append(("HIVE_CHECKPOINT", _CHECKPOINT_FIELDS, checkpoint))
    # Phase 3: HIVE_TOOLS_* overrides create an explicit tools block (absent block
    # stays absent -> legacy mode is preserved)
    if any(k.startswith("HIVE_TOOLS_") for k in environ):
        tools = data.setdefault("tools", {})
        if isinstance(tools, dict):
            for key in ("enabled", "workspace_root", "allow_write", "write_extensions"):
                env_var = f"HIVE_TOOLS_{key.upper()}"
                if env_var in environ:
                    value = environ[env_var]
                    tools[key] = (
                        [v.strip() for v in value.split(",") if v.strip()]
                        if key in ("enabled", "write_extensions")
                        else value
                    )
            if "HIVE_TOOLS_APPROVAL_EXPIRY_SECONDS" in environ:
                tools.setdefault("approval", {})["expiry_seconds"] = environ[
                    "HIVE_TOOLS_APPROVAL_EXPIRY_SECONDS"
                ]
            if "HIVE_TOOLS_BUDGETS_MAX_TOOL_CALLS_PER_RUN" in environ:
                tools.setdefault("budgets", {})["max_tool_calls_per_run"] = environ[
                    "HIVE_TOOLS_BUDGETS_MAX_TOOL_CALLS_PER_RUN"
                ]
    # Phase 4: HIVE_CLOUD_* overrides create an explicit cloud block (absent vars
    # leave the block absent -> legacy behavior preserved)
    if any(k.startswith("HIVE_CLOUD_") for k in environ):
        cloud = data.setdefault("cloud", {})
        if isinstance(cloud, dict):
            if "HIVE_CLOUD_ZERO_COST" in environ:
                raw = environ["HIVE_CLOUD_ZERO_COST"].strip().lower()
                if raw in ("1", "true", "yes", "on"):
                    cloud["zero_cost"] = True
                elif raw in ("0", "false", "no", "off"):
                    cloud["zero_cost"] = False
                else:
                    raise ConfigError(
                        f"HIVE_CLOUD_ZERO_COST={environ['HIVE_CLOUD_ZERO_COST']!r} is not a "
                        "valid boolean; valid: 1/true/yes/on, 0/false/no/off — refusing "
                        "to silently disable zero-cost protection"
                    )
            if "HIVE_CLOUD_MAX_SPEND_USD" in environ:
                cloud["max_spend_usd"] = environ["HIVE_CLOUD_MAX_SPEND_USD"]
    for prefix, fields, section in sections:
        for key in fields:
            env_var = f"{prefix}_{key.upper()}"
            if env_var in environ:
                value = environ[env_var]
                section[key] = (
                    [v.strip() for v in value.split(",") if v.strip()]
                    if key in _LIST_FIELDS
                    else value
                )
    # per-agent fallback overrides; an agent block without an explicit mode
    # inherits the global fallback mode (default: off)
    global_mode = (
        fallback.get("mode", FallbackMode.OFF.value)
        if isinstance(fallback, dict)
        else FallbackMode.OFF.value
    )
    for prefix, agent in agent_prefixes:
        fb: dict[str, Any] | None = None
        for env_key, field in _AGENT_FALLBACK_ENV:
            env_var = f"{prefix}_FALLBACK_{env_key}"
            if env_var in environ:
                fb = agent.setdefault("fallback", {})
                value = environ[env_var]
                fb[field] = (
                    [v.strip() for v in value.split(",") if v.strip()]
                    if field == "fallback_models"
                    else value
                )
        if fb is not None:
            fb.setdefault("mode", global_mode)
    return data


def load_hive_config(path: str | Path, *, environ: Mapping[str, str] | None = None) -> HiveConfig:
    """Load and validate the team YAML config, then apply env overrides."""
    env = os.environ if environ is None else environ
    config_path = Path(path)
    if not config_path.is_file():
        raise ConfigError(
            f"Config file not found: {config_path}. "
            "Pass --agents-config or set HIVE_CONFIG to a YAML file."
        )
    try:
        data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML in {config_path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(
            f"Config file {config_path} must contain a YAML mapping at the top level."
        )
    data = apply_env_overrides(data, env)
    try:
        return HiveConfig.model_validate(data)
    except ValidationError as exc:
        raise ConfigError(f"Invalid configuration in {config_path}:\n{exc}") from exc
