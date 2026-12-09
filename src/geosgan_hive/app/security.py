"""M6 security layer: bearer auth + roles, Host/Origin validation (DNS-rebinding
and CSRF resistance), body limits, rate limiting, redacted errors.

Design rules (M6-E/F):
- credentials ONLY via the Authorization header — never query strings, never logs
- only sha256 digests of tokens are persisted (store meta) or used as identity
- run ids are identifiers, not credentials; object-level ownership is enforced
  per endpoint against the durable runowner record
- errors are typed + redacted; internals never leave the process in responses
"""

from __future__ import annotations

import hashlib
import threading
import time
from typing import Any

from .config import ApiServerConfig

#: response body for every error — never includes internals, stack traces,
#: tokens, paths or argument values
_ERROR_TEMPLATES = {
    400: "bad_request",
    401: "unauthorized",
    403: "forbidden",
    404: "not_found",
    405: "method_not_allowed",
    409: "conflict",
    413: "payload_too_large",
    422: "unprocessable",
    429: "rate_limited",
    500: "internal_error",
}


def token_digest(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


class AuthContext:
    """Authenticated principal for one request. `role` is 'operator' or
    'client'; `identity` is the persisted-safe token digest prefix."""

    __slots__ = ("role", "identity", "raw_digest", "principal_name")

    def __init__(self, role: str, raw_digest: str, slot: str) -> None:
        self.role = role
        self.raw_digest = raw_digest
        self.identity = raw_digest[:16]
        self.principal_name = token_digest(f"geosgan-hive-principal-v1:{slot}")

    @property
    def is_operator(self) -> bool:
        return self.role == "operator"


class Authenticator:
    """Bearer-token authentication. Raw tokens live only in memory; the store
    receives just digests. Rotation/revocation = change env + restart (the
    running process keeps its in-memory set; a restart re-reads config)."""

    def __init__(self, tokens: dict[str, str]) -> None:
        self._by_digest: dict[str, AuthContext] = {}
        for key, tok in tokens.items():
            role = "operator" if key == "operator" else "client"
            d = token_digest(tok)
            if d in self._by_digest:
                raise ValueError("API token slots must have distinct credentials")
            self._by_digest[d] = AuthContext(role, d, key)

    def authenticate(self, authorization: str | None) -> AuthContext | None:
        if not authorization:
            return None
        parts = authorization.split(" ", 1)
        if len(parts) != 2 or parts[0].lower() != "bearer":
            return None
        # Look up the SHA-256 digest; raw credentials never index the mapping.
        d = token_digest(parts[1].strip())
        ctx = self._by_digest.get(d)
        if ctx is None:
            return None
        return ctx

    def digest_for_persistence(self, ctx: AuthContext) -> str:
        return ctx.raw_digest


class RateLimiter:
    """Bounded in-memory token bucket per identity (no background threads)."""

    def __init__(self, per_minute: int, *, now=time.monotonic) -> None:
        self._cap = float(per_minute)
        self._now = now
        self._state: dict[str, tuple[float, float]] = {}
        self._lock = threading.Lock()

    def allow(self, identity: str) -> bool:
        now = self._now()
        with self._lock:
            if len(self._state) > 4096:  # hard bound on the map itself
                self._state.clear()
            tokens, ts = self._state.get(identity, (self._cap, now))
            tokens = min(self._cap, tokens + (now - ts) * (self._cap / 60.0))
            if tokens < 1.0:
                self._state[identity] = (tokens, now)
                return False
            self._state[identity] = (tokens - 1.0, now)
            return True


class SecurityMiddleware:
    """Pure ASGI middleware: Host allowlist (DNS-rebinding protection), Origin
    validation, body-size cap enforced BEFORE any parsing, security headers.
    Forwarded headers (X-Forwarded-*) are NEVER trusted."""

    def __init__(self, app: Any, cfg: ApiServerConfig) -> None:
        self.app = app
        self.cfg = cfg
        self._allowed_hosts = {f"{cfg.host}:{cfg.port}",
                               f"localhost:{cfg.port}", f"[::1]:{cfg.port}"}

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        raw_headers = scope.get("headers", [])
        headers = {k.decode("latin-1").lower(): v.decode("latin-1")
                   for k, v in raw_headers}
        # --- M7-A: duplicate/ambiguous security-critical headers are rejected
        # (request-smuggling hardening: dup Authorization/Host/Content-Length,
        # or Content-Length combined with Transfer-Encoding) ---
        counts: dict[str, int] = {}
        for k, _ in raw_headers:
            counts[k.decode("latin-1").lower()] = counts.get(k.decode("latin-1").lower(), 0) + 1
        if counts.get("authorization", 0) > 1 or counts.get("host", 0) > 1 \
                or counts.get("content-length", 0) > 1:
            await _reject(send, 400, "bad_request")
            return
        if "content-length" in headers and "transfer-encoding" in headers:
            await _reject(send, 400, "bad_request")
            return
        # --- strict Host validation (BadHost-class protection, own layer) ---
        host = headers.get("host", "")
        if host not in self._allowed_hosts:
            await _reject(send, 421, "misdirected_request")
            return
        # --- Origin validation: absent = fine (non-browser); present must be allowed ---
        origin = headers.get("origin")
        if origin is not None and origin not in self.cfg.allowed_origins:
            await _reject(send, 403, "origin_not_allowed")
            return
        # --- body cap BEFORE parsing: Content-Length when present; otherwise the
        # body is pre-read bounded (covers chunked and missing Content-Length) ---
        cl = headers.get("content-length")
        if cl is not None:
            try:
                if int(cl) > self.cfg.max_body_bytes:
                    await _reject(send, 413, "payload_too_large")
                    return
            except ValueError:
                await _reject(send, 400, "bad_request")
                return

        if scope.get("method", "GET") in ("POST", "PUT", "PATCH", "DELETE"):
            # pre-read the request body with a hard cap; memory stays bounded by
            # the cap and the handler never runs on an oversized payload
            buffered: list[dict] = []
            total = 0
            while True:
                message = await receive()
                if message["type"] == "http.request":
                    chunk = message.get("body", b"")
                    total += len(chunk)
                    if total > self.cfg.max_body_bytes:
                        await _reject(send, 413, "payload_too_large")
                        return
                    buffered.append(message)
                    if not message.get("more_body"):
                        break
                elif message["type"] == "http.disconnect":
                    break

            async def receive_replay():
                if buffered:
                    return buffered.pop(0)
                return {"type": "http.disconnect"}

            receive = receive_replay

        async def send_wrapped(message):
            if message["type"] == "http.response.start":
                hdrs = list(message.get("headers", []))
                hdrs.append((b"x-content-type-options", b"nosniff"))
                hdrs.append((b"x-frame-options", b"DENY"))
                hdrs.append((b"cache-control", b"no-store"))
                if origin is not None and origin in self.cfg.allowed_origins:
                    hdrs.append((b"access-control-allow-origin", origin.encode()))
                    hdrs.append((b"vary", b"Origin"))
                message = {**message, "headers": hdrs}
            await send(message)

        await self.app(scope, receive, send_wrapped)


async def _reject(send, status: int, code: str):
    import json

    body = json.dumps({"error": {"code": code, "message": code.replace("_", " ")}}).encode()
    await send({
        "type": "http.response.start", "status": status,
        "headers": [(b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode()),
                    (b"x-content-type-options", b"nosniff")],
    })
    await send({"type": "http.response.body", "body": body})


def error_body(status: int, message: str | None = None) -> dict[str, Any]:
    """Redacted error envelope. `message` must already be safe (fixed phrases)."""
    code = _ERROR_TEMPLATES.get(status, "error")
    return {"error": {"code": code,
                      "message": message or code.replace("_", " ")}}
