from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, StreamingResponse

from ...core.config import Settings
from ...core.openwebui_client import OpenWebUIClient, OpenWebUIError
from .count_tokens import approximate_token_count
from .translate_request import anthropic_to_openai_request
from .translate_response import openai_to_anthropic_response
from .translate_stream import AnthropicStreamTranslator

log = logging.getLogger(__name__)


def _anthropic_error(status: int, err_type: str, message: str) -> JSONResponse:
    return JSONResponse(
        status_code=status,
        content={"type": "error", "error": {"type": err_type, "message": message}},
    )


def build_router(settings: Settings) -> APIRouter:
    router = APIRouter(prefix="/anthropic")

    def _client(request: Request) -> OpenWebUIClient:
        return request.app.state.openwebui_client

    @router.get("/v1/models")
    async def list_models() -> dict[str, Any]:
        models: list[dict[str, Any]] = []
        if settings.default_model:
            models.append(
                {
                    "type": "model",
                    "id": settings.default_model,
                    "display_name": settings.default_model,
                }
            )
        for alias, target in settings.model_aliases.items():
            models.append({"type": "model", "id": alias, "display_name": target})
        return {"data": models, "has_more": False}

    @router.post("/v1/messages/count_tokens")
    async def count_tokens(request: Request) -> dict[str, int]:
        body = await request.json()
        return {"input_tokens": approximate_token_count(body)}

    @router.post("/v1/messages")
    async def messages(request: Request):
        body = await request.json()
        requested_model = body.get("model")
        try:
            upstream_model = settings.resolve_model(requested_model)
        except ValueError as e:
            return _anthropic_error(400, "invalid_request_error", str(e))

        try:
            openai_req, name_map = anthropic_to_openai_request(body, upstream_model)
        except Exception as e:
            log.exception("request translation failed")
            return _anthropic_error(400, "invalid_request_error", f"translation failed: {e}")

        client = _client(request)
        is_stream = bool(body.get("stream"))

        if not is_stream:
            try:
                upstream_resp = await client.chat_completion(openai_req)
            except OpenWebUIError as e:
                return _anthropic_error(
                    e.status if 400 <= e.status < 600 else 502,
                    "api_error",
                    f"upstream OpenWebUI error: {e.body[:300]}",
                )
            return openai_to_anthropic_response(
                upstream_resp, requested_model or upstream_model, name_map
            )

        async def stream_body():
            translator = AnthropicStreamTranslator(
                requested_model or upstream_model, name_map
            )
            try:
                upstream_iter = client.chat_completion_stream(openai_req)
                async for event in translator.translate(upstream_iter):
                    yield event
            except OpenWebUIError as e:
                from ...core.sse import sse_event

                yield sse_event(
                    "error",
                    {
                        "type": "error",
                        "error": {
                            "type": "api_error",
                            "message": f"upstream error {e.status}: {e.body[:300]}",
                        },
                    },
                )

        return StreamingResponse(stream_body(), media_type="text/event-stream")

    return router
