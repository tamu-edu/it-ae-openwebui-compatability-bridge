from __future__ import annotations

import logging
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from .adapters.anthropic import build_router as build_anthropic_router
from .core.config import Settings, load_settings
from .core.openwebui_client import OpenWebUIClient


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or load_settings()
    logging.basicConfig(
        level=settings.log_level.upper(),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        http = httpx.AsyncClient(
            timeout=httpx.Timeout(settings.request_timeout_s, connect=10.0),
        )
        app.state.http = http
        app.state.openwebui_client = OpenWebUIClient(settings, client=http)
        try:
            yield
        finally:
            await http.aclose()

    app = FastAPI(
        title="OpenWebUI Compatibility Bridge",
        version="0.1.0",
        lifespan=lifespan,
    )

    if settings.incoming_shared_secret:

        @app.middleware("http")
        async def shared_secret_check(request: Request, call_next):
            if request.url.path == "/healthz":
                return await call_next(request)
            auth = request.headers.get("authorization") or request.headers.get(
                "x-api-key"
            )
            expected = f"Bearer {settings.incoming_shared_secret}"
            if auth != expected and auth != settings.incoming_shared_secret:
                return JSONResponse(
                    status_code=401,
                    content={
                        "type": "error",
                        "error": {
                            "type": "authentication_error",
                            "message": "invalid bearer for bridge",
                        },
                    },
                )
            return await call_next(request)

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    app.include_router(build_anthropic_router(settings))
    return app


app = create_app()


def run() -> None:
    import uvicorn

    s = load_settings()
    uvicorn.run(
        "bridge.main:app",
        host=s.bind_host,
        port=s.bind_port,
        log_level=s.log_level.lower(),
    )


if __name__ == "__main__":
    run()
