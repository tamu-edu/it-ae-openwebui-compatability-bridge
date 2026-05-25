"""Approximate token count for Anthropic's count_tokens endpoint.

Claude Code calls count_tokens to display context-window UI hints. An exact
count would require the upstream tokenizer (which we don't have); a tiktoken-
based approximation is fine — confirmed with the user 2026-05-25.
"""

from __future__ import annotations

import json
from typing import Any

import tiktoken

_ENCODER = tiktoken.get_encoding("cl100k_base")


def _content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if not isinstance(block, dict):
                continue
            t = block.get("type")
            if t == "text":
                parts.append(block.get("text", ""))
            elif t == "tool_use":
                parts.append(block.get("name", ""))
                parts.append(json.dumps(block.get("input", {})))
            elif t == "tool_result":
                parts.append(_content_to_text(block.get("content", "")))
            elif t == "thinking":
                parts.append(block.get("thinking", ""))
        return "\n".join(parts)
    return ""


def approximate_token_count(body: dict[str, Any]) -> int:
    text_parts: list[str] = []
    sys = body.get("system")
    if isinstance(sys, str):
        text_parts.append(sys)
    elif isinstance(sys, list):
        for b in sys:
            if isinstance(b, dict) and b.get("type") == "text":
                text_parts.append(b.get("text", ""))

    for msg in body.get("messages") or []:
        text_parts.append(_content_to_text(msg.get("content", "")))

    for tool in body.get("tools") or []:
        text_parts.append(tool.get("name", ""))
        text_parts.append(tool.get("description", ""))
        text_parts.append(json.dumps(tool.get("input_schema", {})))

    blob = "\n".join(text_parts)
    return len(_ENCODER.encode(blob, disallowed_special=()))
