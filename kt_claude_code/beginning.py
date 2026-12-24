"""What a conversation began with, and what the model was told since.

The prompt cache holds the system prompt and the tool list of the first step.
Later steps go on with both, and a change is told in front of the next message.
Each recorded turn says what the model knows after it, so this survives a
restart of KohakuTerrarium. A new beginning comes with a change of model, a tool
the list does not have, a system prompt that replaces the former one (every other one,
where KohakuTerrarium keeps a sent prompt itself), and when the turn that began is no
longer in the history (compaction, an edit of the first message).
"""

import hashlib
import importlib.util
import json
import uuid
from dataclasses import dataclass, field, replace
from typing import Any

from kohakuterrarium.llm.base import ToolSchema

# Whether KohakuTerrarium itself keeps a sent system prompt and tells changes in the
# conversation. Another prompt is then meant to be one, and stands in its place: told
# in a user message, the model would trust the former prompt more.
KT_KEEPS_PROMPT = (
    importlib.util.find_spec("kohakuterrarium.core.conversation.sent_prompt")
    is not None
)
TOLD = "Your instructions have changed since this conversation began."
OPENING = "The beginning of your instructions, before the first section, is now:"
SECTIONS = "Each section below replaces the one of the same name:"
ENDED = "These sections of your instructions no longer apply:"
GONE = "These tools are not available any more, do not call them:"
BACK = "These tools are available again:"


@dataclass(frozen=True)
class Beginning:
    """The system prompt, tools and model the cached part of a request has."""

    model: str
    system: str
    # (name, description, parameters as JSON)
    tools: tuple[tuple[str, str, str], ...]
    id: str = field(default_factory=lambda: uuid.uuid4().hex, compare=False)

    def offered(self) -> list[ToolSchema]:
        """The tools every step of the conversation lists."""
        return [ToolSchema(n, d, json.loads(p)) for n, d, p in self.tools]

    def record(self) -> dict[str, Any]:
        tools = [list(tool) for tool in self.tools]
        return {
            "id": self.id,
            "model": self.model,
            "system": self.system,
            "tools": tools,
        }


@dataclass(frozen=True)
class Known:
    """What the model knows: the beginning, and the changes it was told."""

    beginning: Beginning
    # Digest of each section's text, by its name.
    sections: dict[str, str]
    gone: frozenset[str] = frozenset()

    @classmethod
    def start(cls, model: str, system: str, tools: list[ToolSchema] | None) -> "Known":
        listed = tuple(
            (t.name, t.description, json.dumps(t.parameters, ensure_ascii=False))
            for t in tools or []
        )
        texts = _sections(system)
        return cls(
            Beginning(model, system, listed), {n: _digest(t) for n, t in texts.items()}
        )

    def told(
        self,
        model: str,
        system: str,
        tools: list[ToolSchema] | None,
        body: list[dict[str, Any]],
    ) -> "tuple[Known, str] | None":
        """What the model knows after this step, and the note that tells it.

        The note is empty when nothing changed. A section KohakuTerrarium itself
        has put into ``body`` is not repeated. ``None``: only a new beginning
        can hold this step.
        """
        began = self.beginning
        now = {_same(t.name, t.description, t.parameters) for t in tools or []}
        listed = {_same(n, d, json.loads(p)): n for n, d, p in began.tools}
        if model != began.model or bool(now) != bool(listed) or not now <= set(listed):
            return None
        if system != began.system and KT_KEEPS_PROMPT:
            return None
        if _replaced(began.system, system):
            return None
        texts = _sections(system)
        sections = {name: _digest(text) for name, text in texts.items()}
        new = {n: t for n, t in texts.items() if self.sections.get(n) != sections[n]}
        said = _said(body) if new else ""
        new = {name: text for name, text in new.items() if text and text not in said}
        gone = frozenset(name for tool, name in listed.items() if tool not in now)
        note = _note(
            new,
            [name for name in self.sections if name and name not in sections],
            sorted(gone - self.gone),
            sorted(self.gone - gone),
        )
        return replace(self, sections=sections, gone=gone), note

    def record(self, note: str) -> dict[str, Any]:
        """What a turn stores, to be read by :func:`known_after`."""
        return {
            "beginning": self.beginning.id,
            "sections": dict(self.sections),
            "gone": sorted(self.gone),
            "note": note,
        }


def known_after(turns: list[dict[str, Any]]) -> Known | None:
    """What the model knows after ``turns``; ``None`` when that needs a new
    beginning: they do not say, or the turn that began is not among them."""
    known = turns[-1].get("known") if turns else None
    if not isinstance(known, dict):
        return None
    index = began_at(turns, known.get("beginning"))
    if index is None:
        return None
    began = turns[index]["beginning"]
    try:
        tools = tuple((str(n), str(d), str(p)) for n, d, p in began["tools"])
        beginning = Beginning(began["model"], began["system"], tools, began["id"])
        beginning.offered()
        return Known(beginning, dict(known["sections"]), frozenset(known["gone"]))
    except (KeyError, TypeError, ValueError):
        return None


def began_at(turns: list[dict[str, Any]], beginning: str | None) -> int | None:
    """The index of the turn that began with ``beginning``."""
    for index, turn in enumerate(turns):
        began = turn.get("beginning")
        if beginning and isinstance(began, dict) and began.get("id") == beginning:
            return index
    return None


def _sections(system: str) -> dict[str, str]:
    """``system`` cut at its ``## `` headings; the part before them is ``""``."""
    parts: dict[str, list[str]] = {"": []}
    lines = parts[""]
    for line in system.splitlines():
        if line.startswith("## "):
            name, count = line[3:].strip(), 2
            while name in parts:
                name, count = f"{line[3:].strip()} ({count})", count + 1
            lines = parts.setdefault(name, [])
        lines.append(line)
    return {name: "\n".join(part).strip() for name, part in parts.items()}


def _replaced(before: str, now: str) -> bool:
    """Whether no line is left of how ``before`` opened: its first part, which
    says who the model is, or all of it when it begins with a heading."""
    opening = _lines(_sections(before)[""]) or _lines(before)
    return bool(opening) and opening.isdisjoint(_lines(now))


def _lines(text: str) -> set[str]:
    return {line.strip() for line in text.splitlines() if line.strip()}


def _note(
    new: dict[str, str], ended: list[str], gone: list[str], back: list[str]
) -> str:
    parts = []
    if "" in new:
        parts.append(f"{OPENING}\n\n{new['']}")
    named = [text for name, text in new.items() if name]
    if named:
        parts.append("\n\n".join([SECTIONS, *named]))
    if ended:
        parts.append(f"{ENDED} {', '.join(ended)}")
    if gone:
        parts.append(f"{GONE} {', '.join(gone)}")
    if back:
        parts.append(f"{BACK} {', '.join(back)}")
    if not parts:
        return ""
    body = "\n\n".join([TOLD, *parts])
    return f"<system-reminder>\n{body}\n</system-reminder>"


def _said(body: list[dict[str, Any]]) -> str:
    """The text of the user messages in ``body``."""
    return "\n\n".join(
        block["text"]
        for msg in body
        if msg["role"] == "user"
        for block in msg["content"]
        if block.get("type") == "text"
    )


def _same(name: str, description: str, parameters: Any) -> tuple[str, str, str]:
    return name, description, json.dumps(parameters, sort_keys=True)


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()[:16]
