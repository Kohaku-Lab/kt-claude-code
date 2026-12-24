"""A stand-in for the CLI that keeps its session file the way the real one does.

It resumes a file by following ``parentUuid`` from the last entry, appends each
message, answer and deferred call, and answers parallel calls itself. It saves the
system prompt with the first message, and prefers the saved one. So a test can ask what conversation a process would send, and what KT had to write for it.
"""

import json
import os
import uuid
from pathlib import Path
from typing import Any

from claude_agent_sdk import ResultMessage, project_key_for_directory

from tests.conftest import message, result, text_events, tool_events

CHAINED = {"user", "assistant", "attachment", "system"}
# What every call asks for; its keys are not in alphabetical order.
CALL_INPUT = {"screen": "main", "area": {"width": 300, "height": 200}}


class CliStandIn:
    """Every process answers the next of ``replies``: text, or a list of call ids.

    A call is one to ``look`` unless its id names another tool, as in ``c1-draw``.
    """

    def __init__(self, *replies: str | list[str]):
        self.replies = list(replies)
        self.processes: list[_Process] = []
        # What KT put into the session files, as the text it added.
        self.written: list[str] = []
        self.prompts: list[Any] = []
        self.sent: list[tuple[str, Any]] = []
        # The system prompt last sent to the model.
        self.system = ""
        self._left: dict[str, bytes] = {}

    def client(self, options: Any) -> "_Process":
        process = _Process(self, options)
        self.processes.append(process)
        return process

    async def query(self, *, prompt: Any, options: Any):
        """The one-shot ``query`` of the SDK."""
        process = self.client(options)
        await process.connect()
        try:
            await process.query(prompt)
            async for msg in process.receive_messages():
                yield msg
                if isinstance(msg, ResultMessage):
                    return
        finally:
            await process.disconnect()

    @property
    def request(self) -> list[tuple[str, ...]]:
        """The conversation last sent to the model, in short."""
        said = []
        for role, content in self.sent:
            for block in content if isinstance(content, list) else [content]:
                said += _said(role, block)
        return said

    @property
    def files(self) -> set[str]:
        return {p.sid for p in self.processes}


class _Process:
    def __init__(self, cli: CliStandIn, options: Any):
        self.cli = cli
        self.options = options
        self.sid = options.resume or options.session_id or str(uuid.uuid4())
        self.running = False
        self._messages: list[tuple[str, Any]] = []
        self._out: list[Any] = []
        self._tail: str | None = None
        self._system = ""
        self._saved_system = False

    @property
    def path(self) -> Path:
        projects = Path(os.environ["CLAUDE_CONFIG_DIR"]) / "projects"
        folder = projects / project_key_for_directory(self.options.cwd)
        return folder / f"{self.sid}.jsonl"

    async def connect(self) -> None:
        self.running = True
        prompt = self.options.system_prompt
        if isinstance(prompt, dict):
            self._system = Path(prompt["path"]).read_text(encoding="utf-8")
        if not self.options.resume:
            return
        now, before = self.path.read_bytes(), self.cli._left.get(self.sid, b"")
        same = _shared(now, before)
        self.cli.written.append(now[same:].decode("utf-8"))
        entries = [json.loads(line) for line in now.splitlines()]
        by_uuid = {e["uuid"]: e for e in entries if e.get("type") in CHAINED}
        self._tail = list(by_uuid)[-1]
        chain, at = [], self._tail
        while at is not None:
            chain.append(by_uuid[at])
            at = by_uuid[at]["parentUuid"]
        for entry in reversed(chain):
            saved = entry.get("attachment") or {}
            if saved.get("type") == "prompt_snapshot":
                [self._system], self._saved_system = saved["systemPrompt"], True
        self._messages = [
            (e["type"], e["message"]["content"])
            for e in reversed(chain)
            if e["type"] in ("user", "assistant") and not e.get("isApiErrorMessage")
        ]

    async def query(self, prompt: Any, session_id: str = "default") -> None:
        assert self.running
        if not isinstance(prompt, str):
            [only] = [m async for m in prompt]
            prompt = only["message"]["content"]
        self.cli.prompts.append(prompt)
        self._save("user", message={"role": "user", "content": prompt})
        if not self._saved_system:
            snapshot = {"type": "prompt_snapshot", "systemPrompt": [self._system]}
            self._save("attachment", attachment=snapshot)
            self._saved_system = True
        self._messages.append(("user", prompt))
        self.cli.system = self._system
        self.cli.sent = list(self._messages)
        reply = self.cli.replies.pop(0)
        if isinstance(reply, str):
            self._answer([{"type": "text", "text": reply}])
            self._out += message(text_events(reply))
        else:
            self._call(reply)
        self._save("last-prompt")
        done = result()
        done.session_id = self.sid
        self._out.append(done)

    def _call(self, ids: list[str]) -> None:
        events = []
        calls = [(i, i.partition("-")[2] or "look") for i in ids]
        for index, (i, tool) in enumerate(calls):
            self._answer(
                [
                    {
                        "type": "tool_use",
                        "id": i,
                        "name": f"mcp__kt__{tool}",
                        "input": CALL_INPUT,
                    }
                ]
            )
            events += tool_events(i, tool, CALL_INPUT, index)
        marker = {"type": "hook_deferred_tool", "toolUseID": ids[0]}
        name = f"mcp__kt__{calls[0][1]}"
        self._save("attachment", attachment={**marker, "toolName": name})
        for i in ids[1:]:
            block = {"type": "tool_result", "tool_use_id": i, "content": "Again!"}
            self._save("user", message={"role": "user", "content": [block]})
            self._messages.append(("user", [block]))
        self._out += message(events, "tool_use")

    def _answer(self, content: list[dict[str, Any]]) -> None:
        self._save("assistant", message={"role": "assistant", "content": content})
        self._messages.append(("assistant", content))

    def _save(self, kind: str, **fields: Any) -> None:
        entry = {"type": kind, "sessionId": self.sid, **fields}
        if kind in CHAINED:
            entry |= {"uuid": str(uuid.uuid4()), "parentUuid": self._tail}
            self._tail = entry["uuid"]
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "ab") as f:
            f.write(json.dumps(entry).encode("utf-8") + b"\n")

    async def receive_messages(self):
        while self._out:
            yield self._out.pop(0)

    async def disconnect(self) -> None:
        if self.running:
            self.running = False
            self._save("mode")
            self.cli._left[self.sid] = self.path.read_bytes()


def _said(role: str, block: Any) -> list[tuple[str, ...]]:
    if isinstance(block, str):
        block = {"type": "text", "text": block}
    kind = block["type"]
    if kind == "text":
        return [] if block["text"] == "(continue)" else [(role, block["text"])]
    if kind == "tool_use":
        return [("call", block["id"])]
    if kind == "image":
        return [("picture", block["source"]["data"])]
    content = block["content"]
    parts = content if isinstance(content, list) else [content]
    return [("result", block["tool_use_id"])] + [
        said for part in parts for said in _said("tool", part)
    ]


def _shared(now: bytes, before: bytes) -> int:
    """How many bytes ``now`` and ``before`` start with in common, in whole lines."""
    same = 0
    for a, b in zip(now.splitlines(True), before.splitlines(True)):
        if a != b:
            break
        same += len(a)
    return same
