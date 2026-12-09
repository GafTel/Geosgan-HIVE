"""M6 application-API server configuration.

Security defaults (all fail closed): loopback-only bind, bearer-token auth,
strict Host/Origin validation, no public docs, bounded everything. This release
REJECTS any non-loopback bind address.
"""

from __future__ import annotations

import os
from ipaddress import ip_address

from pydantic import BaseModel, ConfigDict, Field, field_validator

#: literal loopback hosts allowed for the server bind (M6-E: nothing else)
LOOPBACK_BIND_HOSTS = ("127.0.0.1", "::1")


def _is_loopback_literal(host: str) -> bool:
    try:
        return ip_address(host).is_loopback
    except ValueError:
        return False


class ApiServerConfig(BaseModel):
    """Operator-controlled application API settings. `extra="forbid"`."""

    model_config = ConfigDict(extra="forbid")

    #: bind host — MUST be a literal loopback address in this release
    host: str = "127.0.0.1"
    port: int = Field(default=8377, ge=1, le=65535)
    #: env var names holding bearer tokens (values never stored/logged raw;
    #: only sha256 digests are persisted). Operator token = full access;
    #: client tokens = submit/observe OWN runs only.
    operator_token_env: str = Field(default="HIVE_API_OPERATOR_TOKEN",
                                    pattern=r"^[A-Z][A-Z0-9_]{0,63}$")
    client_token_envs: tuple[str, ...] = Field(default=("HIVE_API_CLIENT_TOKEN",))
    #: minimum token entropy (chars); startup refuses weaker tokens
    min_token_length: int = Field(default=32, ge=16, le=256)
    #: request body cap, enforced BEFORE parsing (M6-F)
    max_body_bytes: int = Field(default=256 * 1024, ge=1024, le=16 * 1024 * 1024)
    #: response/event caps
    max_response_bytes: int = Field(default=1024 * 1024, ge=1024, le=64 * 1024 * 1024)
    max_events_per_request: int = Field(default=500, ge=1, le=5000)
    #: per-identity token-bucket rate limit (requests/minute)
    rate_limit_per_minute: int = Field(default=120, ge=1, le=100_000)
    #: bounded concurrency: one process, small worker pool, bounded queue,
    #: bounded simultaneous connections (each request body is pre-read bounded,
    #: so total buffering <= max_body_bytes x max_connections)
    max_connections: int = Field(default=64, ge=1, le=1024)
    max_concurrent_runs: int = Field(default=2, ge=1, le=8)
    max_pending_runs: int = Field(default=16, ge=1, le=256)
    #: SSE stream caps (M6-H)
    max_concurrent_streams: int = Field(default=8, ge=1, le=64)
    sse_max_duration_seconds: float = Field(default=300.0, gt=0, le=3600)
    sse_heartbeat_seconds: float = Field(default=15.0, gt=0, le=120)
    sse_poll_seconds: float = Field(default=1.0, gt=0.1, le=10)
    #: artifact download cap
    max_artifact_bytes: int = Field(default=64 * 1024 * 1024, ge=1024,
                                    le=512 * 1024 * 1024)
    #: CORS/Origin allowlist (explicit origins only; never wildcard with
    #: credentials). Empty = no cross-origin requests allowed at all.
    allowed_origins: tuple[str, ...] = Field(default=())
    gui_enabled: bool = False
    resource_profile: str = "custom"
    max_task_chars: int = Field(default=20_000, ge=1, le=20_000)
    memory_enabled: bool = False
    memory_consolidation_enabled: bool = False
    sensitive_notes_enabled: bool = False

    #: public interactive docs (Swagger/ReDoc/OpenAPI) — DISABLED by default
    allow_docs: bool = False

    @field_validator("host")
    @classmethod
    def _loopback_only(cls, v: str) -> str:
        if v not in LOOPBACK_BIND_HOSTS or not _is_loopback_literal(v):
            raise ValueError(
                f"bind host {v!r} rejected: this release binds LITERAL LOOPBACK only "
                f"({LOOPBACK_BIND_HOSTS}); remote/public hosting requires separate "
                "authorization")
        return v

    @field_validator("client_token_envs", "allowed_origins", mode="before")
    @classmethod
    def _tupleize(cls, v):
        if v is None:
            return ()
        if isinstance(v, str):
            return (v,)
        return tuple(v)

    @field_validator("allowed_origins")
    @classmethod
    def _origins_sane(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        for o in v:
            if "*" in o:
                raise ValueError("wildcard origins are never allowed with credentials")
            if not o.startswith(("http://", "https://")):
                raise ValueError(f"origin must be an absolute http(s) URL: {o!r}")
        return v

    def load_tokens(self, environ: dict[str, str] | None = None) -> dict[str, str]:
        """Resolve tokens from env vars. Returns {"operator": token, "client:<digest>": token}.
        Raises at startup on missing/weak tokens (fail closed). Raw values are
        returned once for in-memory comparison; only digests are persisted."""
        env = os.environ if environ is None else environ
        op = env.get(self.operator_token_env, "")
        if len(op) < self.min_token_length:
            raise ValueError(
                f"operator token from {self.operator_token_env} missing or shorter "
                f"than {self.min_token_length} chars — refusing to start (fail closed)")
        out = {"operator": op}
        for name in self.client_token_envs:
            tok = env.get(name, "")
            if tok and len(tok) >= self.min_token_length:
                out[f"client:{name}"] = tok
        return out
