"""Streaming translator: OpenAI Chat Completions SSE -> Anthropic Messages SSE.

This is the most fragile piece of the bridge. It's a state machine that:

  * filters OpenWebUI pipeline-echo chunks (see core.sse.is_pipeline_echo)
  * stops at the FIRST `data: [DONE]` (OpenWebUI emits a second one after echo trailers)
  * strips inline ``<think>...</think>`` from delta.content (LiteLLM duplicates
    thinking via both inline tags AND structured ``thinking_blocks``)
  * translates structured ``thinking_blocks`` into Anthropic thinking content
    blocks, preserving the upstream signature so extended-thinking continuation
    works end-to-end
  * translates tool_call deltas into Anthropic ``input_json_delta`` events
  * emits the full Anthropic event sequence:
      message_start
        (content_block_start -> content_block_delta* -> content_block_stop)*
        message_delta
        message_stop
"""

from __future__ import annotations

import logging
import uuid
from collections.abc import AsyncIterator
from typing import Any

from ...core.sse import is_pipeline_echo, sse_event

log = logging.getLogger(__name__)


_STOP_REASON_MAP = {
    "stop": "end_turn",
    "tool_calls": "tool_use",
    "function_call": "tool_use",
    "length": "max_tokens",
    "content_filter": "end_turn",
}


class _ThinkTagStripper:
    """Strips <think>...</think> spans from a chunked text stream.

    Tags are assumed not to be split mid-token across chunks (the spike confirmed
    this for OpenWebUI). If that assumption breaks, tighten this with a tail buffer.
    """

    OPEN = "<think>"
    CLOSE = "</think>"

    def __init__(self) -> None:
        self.in_think = False

    def feed(self, text: str) -> str:
        out: list[str] = []
        i = 0
        while i < len(text):
            if self.in_think:
                idx = text.find(self.CLOSE, i)
                if idx == -1:
                    return "".join(out)
                self.in_think = False
                i = idx + len(self.CLOSE)
            else:
                idx = text.find(self.OPEN, i)
                if idx == -1:
                    out.append(text[i:])
                    return "".join(out)
                out.append(text[i:idx])
                self.in_think = True
                i = idx + len(self.OPEN)
        return "".join(out)


class AnthropicStreamTranslator:
    def __init__(self, requested_model: str, name_map: dict[str, str] | None = None):
        self.requested_model = requested_model
        self._name_map = name_map or {}
        self._message_id = f"msg_{uuid.uuid4().hex[:24]}"
        self._next_block_index = 0
        self._thinking_index: int | None = None
        self._thinking_open = False
        self._text_index: int | None = None
        self._text_open = False
        self._tool_blocks: dict[int, int] = {}
        self._tool_open: dict[int, bool] = {}
        self._think_stripper = _ThinkTagStripper()
        self._stop_reason: str | None = None
        self._input_tokens: int = 0
        self._output_tokens: int = 0
        self._message_started = False
        self._message_stopped = False

    async def translate(
        self, upstream: AsyncIterator[dict[str, Any] | str]
    ) -> AsyncIterator[bytes]:
        try:
            async for chunk in upstream:
                if chunk == "[DONE]":
                    break
                if not isinstance(chunk, dict):
                    continue
                if is_pipeline_echo(chunk):
                    continue

                if not self._message_started:
                    yield self._emit_message_start()
                    self._message_started = True

                for event in self._handle_chunk(chunk):
                    yield event
        finally:
            if self._message_started and not self._message_stopped:
                for event in self._finalize():
                    yield event

    def _emit_message_start(self) -> bytes:
        return sse_event(
            "message_start",
            {
                "type": "message_start",
                "message": {
                    "id": self._message_id,
                    "type": "message",
                    "role": "assistant",
                    "model": self.requested_model,
                    "content": [],
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {"input_tokens": 0, "output_tokens": 0},
                },
            },
        )

    def _allocate_index(self) -> int:
        idx = self._next_block_index
        self._next_block_index += 1
        return idx

    def _close_thinking(self) -> list[bytes]:
        if not self._thinking_open:
            return []
        out = [
            sse_event(
                "content_block_stop",
                {"type": "content_block_stop", "index": self._thinking_index},
            )
        ]
        self._thinking_open = False
        return out

    def _close_text(self) -> list[bytes]:
        if not self._text_open:
            return []
        out = [
            sse_event(
                "content_block_stop",
                {"type": "content_block_stop", "index": self._text_index},
            )
        ]
        self._text_open = False
        return out

    def _close_tools(self) -> list[bytes]:
        out: list[bytes] = []
        for upstream_idx, bridge_idx in self._tool_blocks.items():
            if self._tool_open.get(upstream_idx):
                out.append(
                    sse_event(
                        "content_block_stop",
                        {"type": "content_block_stop", "index": bridge_idx},
                    )
                )
                self._tool_open[upstream_idx] = False
        return out

    def _handle_chunk(self, chunk: dict[str, Any]) -> list[bytes]:
        events: list[bytes] = []

        if usage := chunk.get("usage"):
            self._input_tokens = usage.get("prompt_tokens", self._input_tokens)
            self._output_tokens = usage.get("completion_tokens", self._output_tokens)

        choices = chunk.get("choices") or []
        if not choices:
            return events

        choice = choices[0]
        delta = choice.get("delta") or {}
        finish_reason = choice.get("finish_reason")

        thinking_blocks = delta.get("thinking_blocks")
        if thinking_blocks:
            events.extend(self._handle_thinking(thinking_blocks))

        raw_content = delta.get("content")
        if isinstance(raw_content, str) and raw_content:
            cleaned = self._think_stripper.feed(raw_content)
            if cleaned:
                events.extend(self._handle_text(cleaned))

        tool_calls = delta.get("tool_calls")
        if tool_calls:
            events.extend(self._handle_tool_calls(tool_calls))

        if finish_reason:
            self._stop_reason = _STOP_REASON_MAP.get(finish_reason, "end_turn")

        return events

    def _handle_thinking(self, blocks: list[dict[str, Any]]) -> list[bytes]:
        out: list[bytes] = []
        if not self._thinking_open:
            if self._text_open:
                out.extend(self._close_text())
            self._thinking_index = self._allocate_index()
            self._thinking_open = True
            out.append(
                sse_event(
                    "content_block_start",
                    {
                        "type": "content_block_start",
                        "index": self._thinking_index,
                        "content_block": {"type": "thinking", "thinking": ""},
                    },
                )
            )

        for tb in blocks:
            if not isinstance(tb, dict):
                continue
            text = tb.get("thinking")
            if isinstance(text, str) and text:
                out.append(
                    sse_event(
                        "content_block_delta",
                        {
                            "type": "content_block_delta",
                            "index": self._thinking_index,
                            "delta": {"type": "thinking_delta", "thinking": text},
                        },
                    )
                )
            sig = tb.get("signature")
            if isinstance(sig, str) and sig:
                out.append(
                    sse_event(
                        "content_block_delta",
                        {
                            "type": "content_block_delta",
                            "index": self._thinking_index,
                            "delta": {"type": "signature_delta", "signature": sig},
                        },
                    )
                )
        return out

    def _handle_text(self, text: str) -> list[bytes]:
        out: list[bytes] = []
        if self._thinking_open:
            out.extend(self._close_thinking())
        if not self._text_open:
            self._text_index = self._allocate_index()
            self._text_open = True
            out.append(
                sse_event(
                    "content_block_start",
                    {
                        "type": "content_block_start",
                        "index": self._text_index,
                        "content_block": {"type": "text", "text": ""},
                    },
                )
            )
        out.append(
            sse_event(
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": self._text_index,
                    "delta": {"type": "text_delta", "text": text},
                },
            )
        )
        return out

    def _handle_tool_calls(self, tool_calls: list[dict[str, Any]]) -> list[bytes]:
        out: list[bytes] = []
        if self._thinking_open:
            out.extend(self._close_thinking())
        if self._text_open:
            out.extend(self._close_text())

        for tc in tool_calls:
            if not isinstance(tc, dict):
                continue
            upstream_idx = tc.get("index", 0)
            fn = tc.get("function") or {}
            tc_id = tc.get("id")
            name = fn.get("name")
            args_fragment = fn.get("arguments")

            if upstream_idx not in self._tool_blocks:
                bridge_idx = self._allocate_index()
                self._tool_blocks[upstream_idx] = bridge_idx
                self._tool_open[upstream_idx] = True
                short_name = name or ""
                original_name = self._name_map.get(short_name, short_name)
                out.append(
                    sse_event(
                        "content_block_start",
                        {
                            "type": "content_block_start",
                            "index": bridge_idx,
                            "content_block": {
                                "type": "tool_use",
                                "id": tc_id or f"toolu_{uuid.uuid4().hex[:24]}",
                                "name": original_name,
                                "input": {},
                            },
                        },
                    )
                )
            else:
                bridge_idx = self._tool_blocks[upstream_idx]

            if isinstance(args_fragment, str) and args_fragment:
                out.append(
                    sse_event(
                        "content_block_delta",
                        {
                            "type": "content_block_delta",
                            "index": bridge_idx,
                            "delta": {
                                "type": "input_json_delta",
                                "partial_json": args_fragment,
                            },
                        },
                    )
                )
        return out

    def _finalize(self) -> list[bytes]:
        out: list[bytes] = []
        out.extend(self._close_thinking())
        out.extend(self._close_text())
        out.extend(self._close_tools())
        out.append(
            sse_event(
                "message_delta",
                {
                    "type": "message_delta",
                    "delta": {
                        "stop_reason": self._stop_reason or "end_turn",
                        "stop_sequence": None,
                    },
                    "usage": {"output_tokens": self._output_tokens},
                },
            )
        )
        out.append(sse_event("message_stop", {"type": "message_stop"}))
        self._message_stopped = True
        return out
