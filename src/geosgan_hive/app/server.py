"""M6 server assembly: FastAPI app with the security middleware, redacted error
handler, docs disabled by default, loopback-only uvicorn. Lazy: nothing here is
imported unless the optional `api` extra is present (see app/__init__.py).
"""

from __future__ import annotations

from typing import Any

from .runtime import ApiRuntime
from .security import SecurityMiddleware, error_body


def create_app(rt: ApiRuntime) -> Any:
    """Build the FastAPI application for a runtime. Requires the `api` extra
    (checked by the caller via app.check_api_deps())."""
    from fastapi import FastAPI, Request
    from fastapi.exceptions import RequestValidationError
    from fastapi.responses import JSONResponse

    cfg = rt.server_config

    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def lifespan(_app):
        yield
        rt.shutdown()  # graceful shutdown: drain workers, close resources

    app = FastAPI(
        title="GEOSGAN HIVE Application API",
        version="v1",
        docs_url=("/v1/docs" if cfg.allow_docs else None),
        redoc_url=None,
        openapi_url=("/v1/openapi.json" if cfg.allow_docs else None),
        lifespan=lifespan,
    )

    # security middleware FIRST: Host/Origin/body-cap before any handler
    app.add_middleware(SecurityMiddleware, cfg=cfg)

    # redacted, typed error envelope for EVERY error path — validation errors
    # included (pydantic detail can echo input values; never return it raw)
    @app.exception_handler(RequestValidationError)
    async def _validation_handler(request: Request, exc: RequestValidationError):
        return JSONResponse(status_code=422, content=error_body(
            422, "request failed validation — rejected"))

    @app.exception_handler(Exception)
    async def _unhandled(request: Request, exc: Exception):
        print(f"[hive-api] internal error on {request.url.path}: "
              f"{type(exc).__name__}", flush=True)  # type name only, no values
        return JSONResponse(status_code=500, content=error_body(500))

    from .routes import register_routes

    register_routes(app, rt)
    if cfg.gui_enabled:
        from importlib.resources import files

        from fastapi.responses import Response

        web = files("geosgan_hive.app").joinpath("web")
        policy = (
            "default-src 'none'; script-src 'self'; style-src 'self'; "
            "connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
        )

        @app.get("/", include_in_schema=False)
        def workspace():
            return Response(web.joinpath("index.html").read_bytes(), media_type="text/html",
                            headers={"Content-Security-Policy": policy,
                                     "Referrer-Policy": "no-referrer"})

        @app.get("/assets/hive.css", include_in_schema=False)
        def stylesheet():
            return Response(web.joinpath("hive.css").read_bytes(), media_type="text/css")

        @app.get("/assets/hive.js", include_in_schema=False)
        def javascript():
            return Response(web.joinpath("hive.js").read_bytes(),
                            media_type="text/javascript")

    return app


def serve(rt: ApiRuntime) -> None:
    """Run the server in the current process. LOOPBACK ONLY — the config
    validator already rejects non-loopback hosts. No reload, no workers >1,
    no proxy headers trusted."""
    import uvicorn

    cfg = rt.server_config
    app = create_app(rt)
    config = uvicorn.Config(app, host=cfg.host, port=cfg.port, workers=1,
                            reload=False, proxy_headers=False, log_level="warning",
                            limit_concurrency=cfg.max_connections,
                            timeout_graceful_shutdown=10)
    server = uvicorn.Server(config)
    server.run()
