from __future__ import annotations

import json
from typing import Any


def sse_event(event: str, data: dict[str, Any]) -> bytes:
    """Format an Anthropic-style SSE event with both `event:` and `data:` lines."""
    return f"event: {event}\ndata: {json.dumps(data, separators=(',', ':'))}\n\n".encode()


def is_pipeline_echo(chunk: dict[str, Any]) -> bool:
    """Return True if the chunk is an OpenWebUI pipeline echo with no real content.

    The spike showed OpenWebUI interleaves echoes after every real chunk:
      {"id": "protected.<Name>-<uuid>", ..., "choices":[{"delta":{"content":""}}]}
    These have no role, no tool_calls, no finish_reason, and empty content.
    """
    choices = chunk.get("choices") or []
    if not choices:
        return False
    delta = choices[0].get("delta") or {}
    finish_reason = choices[0].get("finish_reason")
    if finish_reason:
        return False
    if delta.get("role"):
        return False
    if delta.get("tool_calls"):
        return False
    if delta.get("thinking_blocks"):
        return False
    content = delta.get("content")
    if content is None or content == "":
        return True
    return False
