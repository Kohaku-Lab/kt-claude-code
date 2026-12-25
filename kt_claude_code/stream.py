"""Decode one model step from the Claude Agent SDK message stream.

Text is taken only from partial-message stream events, so error text the CLI
reports as an assistant message never reaches the conversation.
"""

import inspect
from types import SimpleNamespace
from typing import Any

from claude_agent_sdk import (
    AssistantMessage,
    RateLimitEvent,
    ResultMessage,
    StreamEvent,
    SystemMessage,
)

from kohakuterrarium.llm.anthropic.format import (
    KT_CONTENT_KEY,
    apply_delta,
    block_to_dict,
    merge_usage,
    normalise_started_block,
    ordered_blocks,
    tool_calls_from_blocks,
)
from kohakuterrarium.llm.base import NativeToolCall
from kohakuterrarium.llm.openai.sanitize import strip_surrogates
from kohakuterrarium.llm.stream.replay import ReplayFilter
from kohakuterrarium.llm.stream.segments import inject_anthropic_segments
from kohakuterrarium.llm.stream.tool_progress import ToolCallProgress

from kt_claude_code.errors import error_from_result
from kt_claude_code.signs import Tries, thinks, works
from kt_claude_code.transcript import kt_tool_name

# KohakuTerrarium 2.x takes the size of a call only.
_TAKES_TEXT = "read" in inspect.signature(ToolCallProgress.update).parameters
_THINKING = ("thinking", "redacted_thinking")
# The caches Claude writes to, by the name of their tokens in a usage: seconds.
_CACHES = (("ephemeral_5m_input_tokens", 300.0), ("ephemeral_1h_input_tokens", 3600.0))


class StepStream:
    """Feed SDK messages in; read text out, then the step's results."""

    def __init__(self, tries: Tries | None = None) -> None:
        self._tries = tries or Tries()
        self.blocks: dict[int, dict[str, Any]] = {}
        self.usage: dict[str, int] = {}
        # How long the cache lasts that this step wrote to; None when it told none.
        self.cache_lasts: float | None = None
        self.stop_reason = ""
        self.done = False
        self._message_open = False
        self._message_closed = False
        self._replay = ReplayFilter()
        self._progress = ToolCallProgress()
        # Index of the block that the newest message wrote on.
        self._written: int | None = None
        self._error_kind: str | None = None
        self._error_text = ""
        self._rate_limit_note = ""
        self._plan_limit = False
        self._resets_at: float | None = None
        # Prompt size before the CLI compacted on its own; 0 when it did not.
        self.cli_compacted_from = 0
        # The CLI session that holds this step's saved transcript.
        self.session_id = ""

    def feed(self, msg: Any) -> str:
        """Consume one SDK message; returns visible text to stream (maybe empty).

        Raises the mapped exception when the CLI reports an error result.
        """
        if isinstance(msg, StreamEvent):
            if msg.parent_tool_use_id is None:
                return self._event(msg.event)
            return ""
        if isinstance(msg, AssistantMessage):
            return self._assistant(msg)
        if isinstance(msg, RateLimitEvent):
            info = msg.rate_limit_info
            if getattr(info, "status", "") == "rejected":
                limit = getattr(info, "rate_limit_type", None)
                self._resets_at = getattr(info, "resets_at", None)
                # A server that is merely busy names neither.
                self._plan_limit = bool(limit or self._resets_at)
                self._rate_limit_note = (
                    f"usage limit reached ({getattr(info, 'rate_limit_type', '')}, "
                    f"resets at {getattr(info, 'resets_at', '?')})"
                )
            return ""
        if isinstance(msg, SystemMessage) and msg.subtype == "compact_boundary":
            meta = msg.data.get("compact_metadata") or {}
            self.cli_compacted_from = int(meta.get("pre_tokens") or 0)
            return ""
        if isinstance(msg, SystemMessage) and msg.subtype == "api_retry":
            self._asked_again(msg.data)
            return ""
        if isinstance(msg, ResultMessage):
            if not self._redeferred(msg):
                self._result(msg)
        return ""

    def _asked_again(self, data: dict[str, Any]) -> None:
        """The CLI got no answer and sends its request again after a pause."""
        attempt, most = data.get("attempt"), data.get("max_retries")
        if isinstance(attempt, int) and isinstance(most, int):
            self._tries.cli(attempt, max(attempt, most))

    async def report(self) -> None:
        """Tell KT which tool call is being written and what it says so far.

        Call it after each message, in the task that reads the stream.
        """
        index, self._written = self._written, None
        block = self.blocks.get(index) if index is not None else None
        if block is None or block.get("type") != "tool_use":
            return
        said = block.get("_partial_json", "")
        more = {"read": lambda: said} if _TAKES_TEXT else {}
        name = kt_tool_name(str(block.get("name") or ""))
        await self._progress.update(index, name, len(said), **more)

    def _event(self, event: dict[str, Any]) -> str:
        etype = event.get("type")
        works()
        if etype == "message_start":
            if self._message_closed and self.stop_reason:
                self.done = True
                return ""
            if self._message_closed:
                # The connection broke in the answer; the CLI asks for it again.
                self.blocks, self._message_closed = {}, False
                self._replay.begin_attempt()
            self._message_open = True
            usage = (event.get("message") or {}).get("usage")
            self.usage = merge_usage(self.usage, usage)
            self.cache_lasts = _cache_lasts(usage) or self.cache_lasts
        elif etype == "content_block_start":
            idx = int(event.get("index", len(self.blocks)))
            self.blocks[idx] = normalise_started_block(
                block_to_dict(event.get("content_block"))
            )
            if self.blocks[idx].get("type") in _THINKING:
                thinks()
            self._written = idx
        elif etype == "content_block_delta":
            idx = int(event.get("index", len(self.blocks)))
            delta = SimpleNamespace(**(event.get("delta") or {}))
            piece = apply_delta(self.blocks.setdefault(idx, {}), delta)
            self._written = idx
            return self._replay.feed(strip_surrogates(piece)) if piece else ""
        elif etype == "message_delta":
            delta = event.get("delta") or {}
            self.stop_reason = delta.get("stop_reason") or self.stop_reason
            if event.get("usage"):
                self.usage = merge_usage(self.usage, event["usage"])
        elif etype == "message_stop":
            self._message_closed = True
        return ""

    def _assistant(self, msg: AssistantMessage) -> str:
        if msg.error:
            self._error_kind = msg.error
            self._error_text = "".join(
                getattr(block, "text", "") for block in msg.content or []
            )
            return ""
        if self._message_open or self.blocks:
            return ""
        text = ""
        for idx, block in enumerate(msg.content or []):
            data = block_to_dict(block)
            data.setdefault("type", _block_type(block))
            self.blocks[idx] = data
            if data["type"] == "text":
                text += data.get("text", "")
        self.stop_reason = msg.stop_reason or self.stop_reason
        if msg.usage:
            self.usage = merge_usage(self.usage, msg.usage)
        return strip_surrogates(text)

    def _redeferred(self, msg: ResultMessage) -> bool:
        """The empty result the CLI emits when it re-defers a resumed call."""
        return (
            not msg.is_error
            and msg.deferred_tool_use is not None
            and not self._message_open
            and not self._error_kind
        )

    def _result(self, msg: ResultMessage) -> None:
        self.done = True
        self.session_id = msg.session_id or ""
        if msg.is_error or self._error_kind:
            text = self._error_text or msg.result or ""
            if self._rate_limit_note and not self._error_kind:
                self._error_kind = "rate_limit"
                text = f"{text} {self._rate_limit_note}".strip()
            raise error_from_result(
                self._error_kind,
                text,
                status_code=msg.api_error_status,
                terminal_reason=msg.terminal_reason,
                plan_limit=self._plan_limit,
                resets_at=self._resets_at,
            )
        if not self.usage and msg.usage:
            self.usage = merge_usage({}, msg.usage)
        self.stop_reason = self.stop_reason or (msg.stop_reason or "")

    def content_blocks(self) -> list[dict[str, Any]]:
        """Final ordered blocks with tool names mapped back to KT names."""
        blocks = ordered_blocks(self.blocks)
        for block in blocks:
            if block.get("type") == "tool_use":
                block["name"] = kt_tool_name(str(block.get("name") or ""))
        return blocks

    def results(self) -> tuple[list[NativeToolCall], dict[str, int], dict[str, Any]]:
        """``(tool_calls, usage, assistant_extra_fields)`` for the provider."""
        blocks = self.content_blocks()
        fields: dict[str, Any] = {}
        if blocks:
            fields = inject_anthropic_segments({KT_CONTENT_KEY: blocks}, blocks)
        return tool_calls_from_blocks(blocks), self._reported_usage(), fields

    def _reported_usage(self) -> dict[str, int]:
        """Usage for KT, with the prompt at its pre-compaction size if the CLI
        compacted, so KT's own compaction still triggers."""
        usage = dict(self.usage)
        if self.cli_compacted_from > usage.get("prompt_tokens", 0):
            usage["prompt_tokens"] = self.cli_compacted_from
            usage["total_tokens"] = self.cli_compacted_from + usage.get(
                "completion_tokens", 0
            )
        return usage


def _cache_lasts(usage: Any) -> float | None:
    """The shortest life of what a request wrote to the cache, None without any."""
    written = usage.get("cache_creation") if isinstance(usage, dict) else None
    if not isinstance(written, dict):
        return None
    return next((lasts for name, lasts in _CACHES if written.get(name)), None)


def _block_type(block: Any) -> str:
    name = type(block).__name__
    return {
        "TextBlock": "text",
        "ThinkingBlock": "thinking",
        "ToolUseBlock": "tool_use",
    }.get(name, name)
