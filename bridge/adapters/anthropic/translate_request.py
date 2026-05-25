"""Anthropic Messages request -> OpenAI Chat Completions request.

Reference shapes:
  Anthropic: https://docs.anthropic.com/en/api/messages
  OpenAI:    https://platform.openai.com/docs/api-reference/chat/create
"""

from __future__ import annotations

import json
from typing import Any

# Bedrock enforces a 64-character limit on tool names. Claude Code uses MCP
# tool names like `mcp__plugin_cloudflare_cloudflare_bindings__hyperdrive_config_delete`
# which can exceed that. We shorten them to `t{index}` before sending upstream
# and restore the originals from the returned name_map on the way back.
_TOOL_NAME_MAX = 64


def _shorten_name(name: str, index: int) -> str:
    if len(name) <= _TOOL_NAME_MAX:
        return name
    return f"t{index}"


def _flatten_system(system: Any) -> str | None:
    if system is None:
        return None
    if isinstance(system, str):
        return system or None
    if isinstance(system, list):
        parts: list[str] = []
        for block in system:
            if isinstance(block, dict) and block.get("type") == "text":
                text = block.get("text") or ""
                if text:
                    parts.append(text)
        return "\n\n".join(parts) if parts else None
    return None


def _content_blocks_to_openai_user_or_assistant(
    role: str, content: Any
) -> list[dict[str, Any]]:
    """Translate one Anthropic message into one or more OpenAI messages.

    Anthropic puts tool_use and tool_result inside content blocks of user/assistant
    messages. OpenAI splits these into separate messages:
      - assistant message with `tool_calls` (no content or text content)
      - role:"tool" message per tool_result, keyed by tool_call_id
    """
    if isinstance(content, str):
        return [{"role": role, "content": content}]

    if not isinstance(content, list):
        return [{"role": role, "content": ""}]

    text_parts: list[dict[str, Any]] = []
    tool_calls: list[dict[str, Any]] = []
    tool_result_messages: list[dict[str, Any]] = []

    for block in content:
        if not isinstance(block, dict):
            continue
        btype = block.get("type")

        if btype == "text":
            text_parts.append({"type": "text", "text": block.get("text", "")})

        elif btype == "image":
            source = block.get("source") or {}
            stype = source.get("type")
            if stype == "base64":
                media = source.get("media_type", "image/png")
                data = source.get("data", "")
                url = f"data:{media};base64,{data}"
            elif stype == "url":
                url = source.get("url", "")
            else:
                continue
            text_parts.append({"type": "image_url", "image_url": {"url": url}})

        elif btype == "tool_use":
            arguments = block.get("input", {})
            tool_calls.append(
                {
                    "id": block.get("id", ""),
                    "type": "function",
                    "function": {
                        "name": block.get("name", ""),
                        "arguments": json.dumps(arguments, separators=(",", ":")),
                    },
                }
            )

        elif btype == "tool_result":
            tr_content = block.get("content", "")
            if isinstance(tr_content, list):
                joined: list[str] = []
                for c in tr_content:
                    if isinstance(c, dict) and c.get("type") == "text":
                        joined.append(c.get("text", ""))
                tr_text = "\n".join(joined)
            else:
                tr_text = str(tr_content)
            tool_result_messages.append(
                {
                    "role": "tool",
                    "tool_call_id": block.get("tool_use_id", ""),
                    "content": tr_text,
                }
            )

        elif btype == "thinking":
            continue

    out: list[dict[str, Any]] = []

    if role == "assistant":
        msg: dict[str, Any] = {"role": "assistant"}
        if text_parts:
            if len(text_parts) == 1 and text_parts[0]["type"] == "text":
                msg["content"] = text_parts[0]["text"]
            else:
                msg["content"] = text_parts
        else:
            msg["content"] = ""
        if tool_calls:
            msg["tool_calls"] = tool_calls
        out.append(msg)
        out.extend(tool_result_messages)
    else:
        # tool_result messages MUST come before any other user content so that
        # they immediately follow the assistant's tool_use message. Bedrock
        # rejects requests where a non-tool message separates them.
        out.extend(tool_result_messages)
        if text_parts:
            if len(text_parts) == 1 and text_parts[0]["type"] == "text":
                out.append({"role": "user", "content": text_parts[0]["text"]})
            else:
                out.append({"role": "user", "content": text_parts})

    return out


def _translate_tools(
    tools: list[dict[str, Any]] | None,
) -> tuple[list[dict[str, Any]] | None, dict[str, str]]:
    """Returns (openai_tools, name_map) where name_map is {short_name: original_name}."""
    if not tools:
        return None, {}
    out: list[dict[str, Any]] = []
    name_map: dict[str, str] = {}
    for i, tool in enumerate(tools):
        if tool.get("type") and tool["type"] != "custom":
            continue
        original = tool.get("name", "")
        short = _shorten_name(original, i)
        if short != original:
            name_map[short] = original
        out.append(
            {
                "type": "function",
                "function": {
                    "name": short,
                    "description": tool.get("description", ""),
                    "parameters": tool.get("input_schema") or {"type": "object"},
                },
            }
        )
    return (out or None), name_map


def _drop_orphan_tool_calls(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Strip tool_calls from assistant messages whose IDs never get a tool_result.

    Bedrock rejects any assistant tool_use whose corresponding tool_result is
    missing from the next message. This can happen when a turn was interrupted
    mid-stream. We strip the orphan tool_calls (preserving any text content)
    so the conversation history can be replayed without erroring upstream.
    """
    resolved_ids = {
        m.get("tool_call_id") for m in messages if m.get("role") == "tool"
    }
    out: list[dict[str, Any]] = []
    for m in messages:
        if m.get("role") != "assistant" or not m.get("tool_calls"):
            out.append(m)
            continue
        kept = [tc for tc in m["tool_calls"] if tc.get("id") in resolved_ids]
        new_msg = dict(m)
        if kept:
            new_msg["tool_calls"] = kept
        else:
            new_msg.pop("tool_calls", None)
            if not new_msg.get("content"):
                # Assistant message had nothing but orphan tool_calls; drop it.
                continue
        out.append(new_msg)
    return out


def _translate_tool_choice(tc: Any, name_map: dict[str, str]) -> Any:
    if tc is None:
        return None
    if isinstance(tc, dict):
        t = tc.get("type")
        if t == "auto":
            return "auto"
        if t == "any":
            return "required"
        if t == "tool":
            original = tc.get("name", "")
            # look up shortened name if it was shortened
            short = next((k for k, v in name_map.items() if v == original), original)
            return {"type": "function", "function": {"name": short}}
        if t == "none":
            return "none"
    return None


def anthropic_to_openai_request(
    body: dict[str, Any], upstream_model: str
) -> tuple[dict[str, Any], dict[str, str]]:
    """Returns (openai_request, name_map) where name_map is {short_name: original_name}.

    name_map is non-empty only when one or more tool names exceeded 64 chars and
    were shortened. Pass it to the response/stream translators to restore originals.
    """
    messages: list[dict[str, Any]] = []
    system_text = _flatten_system(body.get("system"))
    if system_text:
        messages.append({"role": "system", "content": system_text})

    for msg in body.get("messages", []) or []:
        role = msg.get("role", "user")
        if role not in ("user", "assistant"):
            continue
        messages.extend(
            _content_blocks_to_openai_user_or_assistant(role, msg.get("content", ""))
        )

    messages = _drop_orphan_tool_calls(messages)

    out: dict[str, Any] = {
        "model": upstream_model,
        "messages": messages,
    }

    if (mt := body.get("max_tokens")) is not None:
        out["max_tokens"] = mt
    if (temp := body.get("temperature")) is not None:
        out["temperature"] = temp
    if (top_p := body.get("top_p")) is not None:
        out["top_p"] = top_p
    if (stop := body.get("stop_sequences")) is not None:
        out["stop"] = stop

    tools, name_map = _translate_tools(body.get("tools"))
    if tools:
        out["tools"] = tools

    if (tc := _translate_tool_choice(body.get("tool_choice"), name_map)) is not None:
        out["tool_choice"] = tc

    return out, name_map
