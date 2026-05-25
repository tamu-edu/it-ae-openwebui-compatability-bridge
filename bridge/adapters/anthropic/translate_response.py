"""Non-streaming OpenAI Chat Completion response -> Anthropic Messages response."""

from __future__ import annotations

import json
import re
import uuid
from typing import Any

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


_STOP_REASON_MAP = {
    "stop": "end_turn",
    "tool_calls": "tool_use",
    "function_call": "tool_use",
    "length": "max_tokens",
    "content_filter": "end_turn",
}


def _strip_think_tags(text: str) -> str:
    return _THINK_RE.sub("", text)


def _build_thinking_blocks(thinking_blocks: Any) -> list[dict[str, Any]]:
    """Translate LiteLLM/OpenWebUI thinking_blocks into Anthropic thinking blocks.

    LiteLLM emits: [{"type": "thinking", "thinking": "...", "signature": "..."}]
    Anthropic expects the same shape, so this is mostly normalization.
    """
    out: list[dict[str, Any]] = []
    if not isinstance(thinking_blocks, list):
        return out
    text_acc: list[str] = []
    sig: str | None = None
    for tb in thinking_blocks:
        if not isinstance(tb, dict):
            continue
        if (t := tb.get("thinking")) is not None:
            text_acc.append(str(t))
        if (s := tb.get("signature")) is not None:
            sig = str(s)
    text = "".join(text_acc).strip()
    if text or sig:
        block: dict[str, Any] = {"type": "thinking", "thinking": text}
        if sig:
            block["signature"] = sig
        out.append(block)
    return out


def openai_to_anthropic_response(
    upstream: dict[str, Any],
    requested_model: str,
    name_map: dict[str, str] | None = None,
) -> dict[str, Any]:
    choices = upstream.get("choices") or []
    choice = choices[0] if choices else {}
    message = choice.get("message") or {}
    finish_reason = choice.get("finish_reason") or "stop"

    content_blocks: list[dict[str, Any]] = []

    content_blocks.extend(_build_thinking_blocks(message.get("thinking_blocks")))

    raw_text = message.get("content")
    if isinstance(raw_text, str) and raw_text:
        cleaned = _strip_think_tags(raw_text).strip()
        if cleaned:
            content_blocks.append({"type": "text", "text": cleaned})

    for tc in message.get("tool_calls") or []:
        fn = tc.get("function") or {}
        args_str = fn.get("arguments") or "{}"
        try:
            parsed = json.loads(args_str) if args_str else {}
        except json.JSONDecodeError:
            parsed = {"_raw": args_str}
        short_name = fn.get("name", "")
        original_name = (name_map or {}).get(short_name, short_name)
        content_blocks.append(
            {
                "type": "tool_use",
                "id": tc.get("id") or f"toolu_{uuid.uuid4().hex[:24]}",
                "name": original_name,
                "input": parsed,
            }
        )

    if not content_blocks:
        content_blocks.append({"type": "text", "text": ""})

    usage = upstream.get("usage") or {}
    anthropic_usage = {
        "input_tokens": usage.get("prompt_tokens", 0),
        "output_tokens": usage.get("completion_tokens", 0),
    }

    return {
        "id": upstream.get("id") or f"msg_{uuid.uuid4().hex[:24]}",
        "type": "message",
        "role": "assistant",
        "model": requested_model,
        "content": content_blocks,
        "stop_reason": _STOP_REASON_MAP.get(finish_reason, "end_turn"),
        "stop_sequence": None,
        "usage": anthropic_usage,
    }
