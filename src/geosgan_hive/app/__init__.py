"""M6 application API (OPTIONAL `api` extra: fastapi + uvicorn).

Everything in this package is LAZY: importing `geosgan_hive` never imports
fastapi/uvicorn. Use `check_api_deps()` for a fail-closed capability check and
`create_app()` / `serve()` to build the server. Without the extra installed,
calling those raises ApiExtraMissingError — the core package keeps working.
"""

from __future__ import annotations

from typing import Any

#: Exact tested pins for the optional `api` extra (pyproject). Mirrors the R1
#: SDK-pin pattern: only these exact versions are accepted at runtime.
API_EXTRA_PINS: dict[str, str] = {
    "fastapi": "0.165.0",
    "uvicorn": "0.55.0",
    "starlette": "1.10.0",
}


class ApiExtraMissingError(RuntimeError):
    """Raised (fail closed) when the application API is used without the
    optional `api` extra installed."""


def check_api_deps() -> dict[str, str]:
    """Fail-closed check: the `api` extra must be installed, IMPORTABLE and at
    the EXACT pinned versions. Returns {package: version} on success."""
    import importlib
    import importlib.metadata as md

    out: dict[str, str] = {}
    for pkg, want in API_EXTRA_PINS.items():
        try:
            got = md.version(pkg)
        except md.PackageNotFoundError as exc:
            raise ApiExtraMissingError(
                f"optional 'api' extra missing: package {pkg!r} is not installed — "
                f"install with: pip install -e \".[api]\" (pinned {pkg}=={want})"
            ) from exc
        if got != want:
            raise ApiExtraMissingError(
                f"optional 'api' extra version mismatch: {pkg}=={got} installed, "
                f"exactly {pkg}=={want} is required (fail closed)")
        try:
            importlib.import_module(pkg)
        except ImportError as exc:
            raise ApiExtraMissingError(
                f"optional 'api' extra present but not importable: {pkg!r} "
                f"({exc}) — fail closed") from exc
        out[pkg] = got
    return out


def create_app(*args: Any, **kwargs: Any) -> Any:
    """Build the FastAPI application (lazy import; requires the `api` extra)."""
    check_api_deps()
    from .server import create_app as _create_app

    return _create_app(*args, **kwargs)


def serve(*args: Any, **kwargs: Any) -> Any:
    """Run the application API server (loopback only; requires the extra)."""
    check_api_deps()
    from .server import serve as _serve

    return _serve(*args, **kwargs)


__all__ = [
    "API_EXTRA_PINS",
    "ApiExtraMissingError",
    "check_api_deps",
    "create_app",
    "serve",
]
