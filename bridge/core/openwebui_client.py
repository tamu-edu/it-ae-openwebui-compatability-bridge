from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator
from typing import Any

import httpx

from .config import Settings

log = logging.getLogger(__name__)


class OpenWebUIError(Exception):
    def __init__(self, status: int, body: str):
        super().__init__(f"OpenWebUI returned {status}: {body[:500]}")
        self.status = status
        self.body = body


class OpenWebUIClient:
    """Thin async client for OpenWebUI's /api/chat/completions.

    Handles auth, JSON in/out, and SSE streaming. Does NOT do any noise
    filtering or translation — that lives in adapters or shared sse utils.
    """

    def __init__(self, settings: Settings, client: httpx.AsyncClient | None = None):
        self.settings = settings
        self._client = client or httpx.AsyncClient(
            timeout=httpx.Timeout(settings.request_timeout_s, connect=10.0),
        )
        self._owned_client = client is None

    async def aclose(self) -> None:
        if self._owned_client:
            await self._client.aclose()

    @property
    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.settings.openwebui_token}",
            "Content-Type": "application/json",
        }

    @property
    def _url(self) -> str:
        return f"{self.settings.openwebui_base_url}/api/chat/completions"

    async def chat_completion(self, body: dict[str, Any]) -> dict[str, Any]:
        body = {**body, "stream": False}
        resp = await self._client.post(self._url, headers=self._headers, json=body)
        if resp.status_code >= 400:
            raise OpenWebUIError(resp.status_code, resp.text)
        return resp.json()

    async def chat_completion_stream(
        self, body: dict[str, Any]
    ) -> AsyncIterator[dict[str, Any] | str]:
        """Yield parsed JSON chunks from the upstream SSE stream.

        Yields:
          - dict for each `data: {...}` chunk
          - string "[DONE]" when the upstream sends `data: [DONE]`

        Caller is responsible for filtering pipeline echoes and stopping at
        the first [DONE].
        """
        body = {
            **body,
            "stream": True,
            "stream_options": {"include_usage": True, **(body.get("stream_options") or {})},
        }
        async with self._client.stream(
            "POST", self._url, headers=self._headers, json=body
        ) as resp:
            if resp.status_code >= 400:
                err_body = (await resp.aread()).decode("utf-8", errors="replace")
                raise OpenWebUIError(resp.status_code, err_body)
            async for line in resp.aiter_lines():
                if not line:
                    continue
                if not line.startswith("data:"):
                    log.debug("ignoring non-data SSE line: %r", line[:120])
                    continue
                payload = line[5:].lstrip()
                if payload == "[DONE]":
                    yield "[DONE]"
                    continue
                try:
                    yield json.loads(payload)
                except json.JSONDecodeError:
                    log.warning("malformed SSE chunk, skipping: %r", payload[:200])
                    continue
