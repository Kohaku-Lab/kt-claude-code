"""Turn KohakuTerrarium history into a Claude Code transcript and a prompt.

The CLI resumes the transcript as real prior turns; the prompt becomes the new
user message of this step.
"""

import json
import re
import uuid
from collections.abc import Collection
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from kohakuterrarium.llm.anthropic.format import prepare_messages

from kt_claude_code.beginning import Known, began_at
from kt_claude_code.images import fit_images
from kt_claude_code.references import references, replace
from kt_claude_code.session_file import CONVERSATION_TYPES, digest

TOOL_PREFIX = "mcp__kt__"
CONTINUE_PROMPT = "(continue)"
START_TEXT = "(conversation start)"
_KEPT_BLOCK_TYPES = frozenset({"text", "image", "document", "tool_use", "tool_result"})
# Assistant extra field holding the CLI's own transcript entries for that turn.
TURN_KEY = "_kt_claude_code_turn"
_DEFERRED = "hook_deferred_tool"
# The CLI's record of the system prompt, which it prefers to the current one.
_PROMPT = "prompt_snapshot"
# The model name the CLI gives the assistant messages it inserts itself.
_SYNTHETIC_MODEL = "<synthetic>"
_UNSAFE_ID = re.compile(r"[^a-zA-Z0-9_-]")


def cli_tool_name(name: str) -> str:
    """The name the CLI shows the model for a KT tool."""
    return f"{TOOL_PREFIX}{name}"


def kt_tool_name(name: str) -> str:
    """The KT tool name behind a CLI tool name."""
    return name.removeprefix(TOOL_PREFIX)


def safe_tool_id(raw: str) -> str:
    """A tool-use id the API accepts (``[a-zA-Z0-9_-]+``), stable for one input."""
    return _UNSAFE_ID.sub("_", raw or "") or "toolu_kt"


@dataclass
class TranscriptPlan:
    """One model step: system prompt, prior turns, and the new prompt."""

    system: str
    history: list[dict[str, Any]] = field(default_factory=list)
    # Text, or the content blocks of a tool-result message.
    prompt: str | list[dict[str, Any]] = CONTINUE_PROMPT
    turns: list[dict[str, Any]] = field(default_factory=list)


def plan_transcript(
    messages: list[dict[str, Any]],
    *,
    defer_calls: bool = True,
    tool_names: Collection[str] | None = None,
    beginning: str | None = None,
) -> TranscriptPlan:
    """Split KT messages into the system prompt, resumable history and a prompt.

    A final user message without tool results becomes the prompt, and so does
    one answering the single tool call of the assistant turn before it (the
    CLI takes it as the result of its deferred call; it resumes only one).
    That needs the step's tools, so ``defer_calls=False`` turns it off, and the
    called tool must be one of ``tool_names`` (``None``: any), because the CLI
    refuses to resume a call to a tool it does not have.
    Anything else stays in history and the prompt is :data:`CONTINUE_PROMPT`.
    Turns before the one that began with ``beginning`` (``None``: all of them)
    lose the prompt they were recorded with and what they told of its changes.
    """
    turns = recorded_turns(messages)
    first = began_at(turns, beginning)
    old = len(turns) if first is None else first
    turns = [_without_prompt(turn) for turn in turns[:old]] + turns[old:]
    system, history = conversation(messages)
    history = fit_images(history)
    if history and history[0]["role"] != "user":
        history.insert(0, {"role": "user", "content": [_text(START_TEXT)]})
    prompt: str | list[dict[str, Any]] = CONTINUE_PROMPT
    if history and history[-1]["role"] == "user":
        content = history[-1]["content"]
        text = _plain_text(content)
        if text is not None:
            history.pop()
            prompt = text
        elif not _has_results(content) or (
            defer_calls and _answers_calls(history, tool_names)
        ):
            history.pop()
            prompt = content
    return TranscriptPlan(system=system, history=history, prompt=prompt, turns=turns)


def recorded_turns(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The turns :func:`record_turn` put on ``messages``, oldest first."""
    recorded = [
        read_turn(msg.get(TURN_KEY))
        for msg in messages
        if msg.get("role") == "assistant"
    ]
    return [turn for turn in recorded if turn is not None]


def with_note(
    prompt: str | list[dict[str, Any]], note: str
) -> str | list[dict[str, Any]]:
    """``prompt`` with ``note`` as a block of its own, behind any tool results."""
    if not note:
        return prompt
    blocks = [_text(prompt)] if isinstance(prompt, str) else prompt
    results = [b for b in blocks if b.get("type") == "tool_result"]
    rest = [b for b in blocks if b.get("type") != "tool_result"]
    return [*results, _text(note), *rest]


def conversation(
    messages: list[dict[str, Any]],
) -> tuple[str, list[dict[str, Any]]]:
    """KT messages as ``(system, body)``: what the model sees, images unresized."""
    system, body = prepare_messages(messages)
    cleaned = [
        {"role": msg["role"], "content": _clean_content(msg["content"])} for msg in body
    ]
    return system, _merge_same_role([msg for msg in cleaned if msg["content"]])


def reply_signature(blocks: list[dict[str, Any]]) -> list[tuple[str, ...]]:
    """The signature a step's reply has once KT stores it in its history."""
    return _signature(_clean_content(blocks))


def body_digest(body: list[dict[str, Any]]) -> str:
    """A fingerprint of a body that later edits to its objects cannot change."""
    return digest(body)


def continuation(
    body: list[dict[str, Any]],
    held_size: int,
    held_digest: str,
    reply: list[tuple[str, ...]],
    pending: frozenset[str],
) -> str | list[dict[str, Any]] | None:
    """The prompt that carries a live CLI to ``body``, if one message can.

    The CLI last ran a step whose body had ``held_size`` messages and digest
    ``held_digest``; ``reply`` is the signature of its answer and ``pending``
    the tool calls that answer left open. A match needs ``body`` to be that
    body, that answer, and one new user message answering every pending call.
    """
    if len(body) != held_size + 2 or body_digest(body[:held_size]) != held_digest:
        return None
    answer, new = body[-2], body[-1]
    if answer["role"] != "assistant" or new["role"] != "user":
        return None
    if _signature(answer["content"]) != reply:
        return None
    results = {
        b.get("tool_use_id") for b in new["content"] if b.get("type") == "tool_result"
    }
    if results != set(pending):
        return None
    [fitted] = fit_images([new])
    text = _plain_text(fitted["content"])
    return text if text is not None else fitted["content"]


def transcript_entries(
    history: list[dict[str, Any]],
    *,
    session_id: str = "",
    cwd: str,
    version: str,
    model: str,
    turns: list[dict[str, Any]] | None = None,
    defer_calls: bool = True,
    tool_names: Collection[str] | None = None,
) -> list[dict[str, Any]]:
    """CLI transcript lines for ``history``, chained by ``parentUuid``.

    Inline images are resized to the API limits.

    An assistant turn that matches a recorded turn (see :func:`record_turn`)
    is replayed from the CLI's own entries, so the request it rebuilds is
    byte-identical to the one it sent and the prompt cache still applies.
    Results the CLI wrote itself for the turn's calls are left out
    (see :func:`_without_cli_results`).
    Without ``defer_calls`` (a step with no tools) deferred-call markers are
    left out: the CLI would try to re-run those calls. So are recorded ones of
    tools outside ``tool_names``. They are not part of the request, so the cache
    is unaffected.
    """
    now = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
    timestamp = now.replace("+00:00", "Z")
    pending = list(turns or [])
    deferred: list[dict[str, Any]] = []
    entries: list[dict[str, Any]] = []
    sources: list[dict[str, Any] | None] = []
    for msg in history:
        turn = _take_turn(pending, msg) if msg["role"] == "assistant" else None
        turn = _with_its_texts(turn, sources) if turn is not None else None
        if turn is not None:
            if turn["prompt"] != CONTINUE_PROMPT:
                entries.pop()
                sources.pop()
            for raw in _without_cli_results(turn["entries"]):
                if _is_deferred(raw) and not (
                    defer_calls and _known(raw["attachment"], tool_names, "toolName")
                ):
                    continue
                entries.append(dict(raw))
                sources.append(None)
            deferred = []
            continue
        entry_uuid = str(uuid.uuid4())
        message: dict[str, Any] = {"role": msg["role"], "content": msg["content"]}
        if msg["role"] == "assistant":
            has_tool_use = any(b.get("type") == "tool_use" for b in msg["content"])
            message.update(
                model=model,
                id=f"msg_kt_{entry_uuid.replace('-', '')[:24]}",
                type="message",
                stop_reason="tool_use" if has_tool_use else "end_turn",
                stop_sequence=None,
                usage={"input_tokens": 0, "output_tokens": 0},
            )
        entries.append(
            {
                "type": msg["role"],
                "message": message,
                "uuid": entry_uuid,
                "timestamp": timestamp,
                "userType": "external",
                "entrypoint": "sdk-py",
                "cwd": cwd,
                "version": version,
            }
        )
        sources.append(msg)
        deferred = [
            {
                "type": "attachment",
                "attachment": _deferred_call(block),
                "uuid": str(uuid.uuid4()),
                "timestamp": timestamp,
                "userType": "external",
                "entrypoint": "sdk-py",
                "cwd": cwd,
                "version": version,
            }
            for block in msg["content"]
            if msg["role"] == "assistant" and block.get("type") == "tool_use"
        ]
    if defer_calls and history and history[-1]["role"] == "assistant":
        entries.extend(deferred)
    entries = _without_stale_markers(entries)
    carriers = [e for e in entries if isinstance(e.get("message"), dict)]
    fitted = fit_images([e["message"] for e in carriers])
    for entry, message in zip(carriers, fitted):
        entry["message"] = message
    parent: str | None = None
    for entry in entries:
        entry.update(parentUuid=parent, isSidechain=False, sessionId=session_id)
        parent = entry["uuid"]
    return entries


def unsent_reply(last: dict[str, Any]) -> dict[str, Any]:
    """An assistant entry after ``last`` that the CLI leaves out of the request.

    Without one, a transcript ending in a user entry gets a reply from the CLI
    ("No response requested."), which the model reads as its own words.
    """
    entry_uuid = str(uuid.uuid4())
    return {
        **last,
        "type": "assistant",
        "uuid": entry_uuid,
        "parentUuid": last["uuid"],
        "isApiErrorMessage": True,
        "message": {
            "role": "assistant",
            "id": f"msg_kt_{entry_uuid.replace('-', '')[:24]}",
            "type": "message",
            "model": _SYNTHETIC_MODEL,
            "content": [{"type": "text", "text": CONTINUE_PROMPT}],
            "stop_reason": "stop_sequence",
            "stop_sequence": "",
            "usage": {"input_tokens": 0, "output_tokens": 0},
        },
    }


def record_turn(
    prompt: str | list[dict[str, Any]],
    new_entries: list[dict[str, Any]],
    *,
    known: Known | None = None,
    note: str = "",
    begins: bool = False,
) -> dict[str, Any] | None:
    """The :data:`TURN_KEY` value for one step, from the entries the CLI saved.

    Pictures and other long texts of ``prompt`` are references in it. Each entry
    is a line of JSON, because KT's session does not keep the order of keys.
    ``known`` is what the model knows after the step and ``note`` what it was told
    in it; a turn that ``begins`` holds the beginning too.
    """
    kept = [e for e in new_entries if e.get("type") in CONVERSATION_TYPES]
    if len(_entry_blocks(kept, "assistant", "tool_use")) > 1:
        kept = [e for e in kept if not _is_deferred(e)]
    if not any(e["type"] == "assistant" for e in kept):
        return None
    names = references(prompt)
    turn: dict[str, Any] = {"prompt": replace(prompt, names)}
    if known is not None:
        turn["known"] = known.record(note)
        if begins:
            turn["beginning"] = known.beginning.record()
            names = names | references(known.beginning.system)
    turn["entries"] = [json.dumps(replace(e, names), ensure_ascii=False) for e in kept]
    return turn


def read_turn(turn: Any) -> dict[str, Any] | None:
    """A turn :func:`record_turn` made, its entries parsed; ``None`` if it is none.

    Versions up to 0.4.3 stored the entries as objects.
    """
    if (
        not isinstance(turn, dict)
        or not isinstance(turn.get("prompt"), (str, list))
        or not isinstance(turn.get("entries"), list)
    ):
        return None
    try:
        entries = [json.loads(e) if isinstance(e, str) else e for e in turn["entries"]]
    except json.JSONDecodeError:
        return None
    if not all(isinstance(e, dict) and "uuid" in e for e in entries):
        return None
    read = {"prompt": turn["prompt"], "entries": entries}
    read |= {
        k: turn[k] for k in ("known", "beginning") if isinstance(turn.get(k), dict)
    }
    system = read.get("beginning", {}).get("system")
    texts = {name: text for text, name in references(system).items()}
    return {**read, "entries": replace(entries, texts)}


def _take_turn(
    pending: list[dict[str, Any]], msg: dict[str, Any]
) -> dict[str, Any] | None:
    """Pop the first recorded turn whose assistant output equals ``msg``."""
    wanted = _signature(msg["content"])
    for index, turn in enumerate(pending):
        recorded = [
            block
            for e in turn["entries"]
            if e["type"] == "assistant"
            and (e.get("message") or {}).get("model") != _SYNTHETIC_MODEL
            for block in (e.get("message") or {}).get("content") or []
            if isinstance(block, dict)
        ]
        if _signature(recorded) == wanted:
            del pending[: index + 1]
            return turn
    return None


def _with_its_texts(
    turn: dict[str, Any], sources: list[dict[str, Any] | None]
) -> dict[str, Any] | None:
    """``turn`` with its references resolved from the message before it.

    ``None`` when the entries before it do not end the way its step began. A
    turn that holds its texts itself, as older versions recorded it, is fine.
    """
    prompt = turn["prompt"]
    if prompt == CONTINUE_PROMPT:
        return turn
    last = sources[-1] if sources else None
    if last is None or last["role"] != "user":
        return None
    said = last["content"] if isinstance(prompt, list) else _plain_text(last["content"])
    names = references(said)
    if replace(prompt, names) != replace(said, names):
        return None
    return replace(turn, {name: text for text, name in names.items()})


def _without_prompt(turn: dict[str, Any]) -> dict[str, Any]:
    """``turn`` without the prompt it was recorded with and the note of a change."""
    note = turn.get("known", {}).get("note")
    entries = []
    for entry in turn["entries"]:
        if (entry.get("attachment") or {}).get("type") == _PROMPT:
            continue
        message = entry.get("message") or {}
        content = message.get("content")
        if note and entry.get("type") == "user" and isinstance(content, list):
            content = [b for b in content if b != _text(note)]
            entry = {**entry, "message": {**message, "content": content}}
        entries.append(entry)
    return {**turn, "entries": entries}


def _known(
    call: dict[str, Any], tool_names: Collection[str] | None, key: str = "name"
) -> bool:
    """Whether the step has the tool ``call`` names under ``key``."""
    return tool_names is None or kt_tool_name(str(call.get(key))) in tool_names


def _has_results(content: list[dict[str, Any]]) -> bool:
    return any(block.get("type") == "tool_result" for block in content)


def _answers_calls(
    history: list[dict[str, Any]], tool_names: Collection[str] | None
) -> bool:
    """Whether the last message answers the one tool call of the turn before."""
    if len(history) < 2 or history[-2]["role"] != "assistant":
        return False
    calls = [b for b in history[-2]["content"] if b.get("type") == "tool_use"]
    results = [
        b.get("tool_use_id")
        for b in history[-1]["content"]
        if b.get("type") == "tool_result"
    ]
    return (
        len(calls) == 1
        and results == [calls[0].get("id")]
        and _known(calls[0], tool_names)
    )


def _without_cli_results(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """A turn's entries minus the results the CLI gave the turn's own calls.

    KT runs the calls after the turn, so a result recorded inside it is never
    KT's. The CLI defers one call only when it is alone; of parallel calls it
    answers all but the first with an error asking to make the call again. It
    keeps the first result of each call, so replaying that error would hide
    KT's result from the model.
    """
    calls = {b.get("id") for b in _entry_blocks(entries, "assistant", "tool_use")}
    return [
        e
        for e in entries
        if not any(
            b.get("tool_use_id") in calls
            for b in _entry_blocks([e], "user", "tool_result")
        )
    ]


def _without_stale_markers(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """``entries`` with deferred-call markers only for calls that wait for a result.

    The CLI resumes at the last marker it finds. When that call is no longer in
    the transcript, as after a compaction, or has its result, it says "Continue
    from where you left off." to the model itself, and KT's message goes unread.
    """
    calls = {b.get("id") for b in _entry_blocks(entries, "assistant", "tool_use")}
    results = _entry_blocks(entries, "user", "tool_result")
    waiting = calls - {b.get("tool_use_id") for b in results}
    return [
        e
        for e in entries
        if not _is_deferred(e) or e["attachment"].get("toolUseID") in waiting
    ]


def _entry_blocks(
    entries: list[dict[str, Any]], entry_type: str, block_type: str
) -> list[dict[str, Any]]:
    """The ``block_type`` blocks in the ``entry_type`` entries of a transcript."""
    return [
        block
        for e in entries
        if e.get("type") == entry_type
        for block in (e.get("message") or {}).get("content") or []
        if isinstance(block, dict) and block.get("type") == block_type
    ]


def _is_deferred(entry: dict[str, Any]) -> bool:
    return (entry.get("attachment") or {}).get("type") == _DEFERRED


def _deferred_call(block: dict[str, Any]) -> dict[str, Any]:
    """The CLI's record of a tool call its PreToolUse hook deferred."""
    return {
        "type": _DEFERRED,
        "toolUseID": block.get("id"),
        "toolName": block.get("name"),
        "toolInput": block.get("input") or {},
        "hookName": "settings",
        "hookEvent": "PreToolUse",
        "permissionMode": "default",
    }


def _signature(blocks: list[dict[str, Any]]) -> list[tuple[str, ...]]:
    """What identifies an assistant turn: its text and its tool calls."""
    out: list[tuple[str, ...]] = []
    for block in blocks:
        if block.get("type") == "text" and str(block.get("text") or "").strip():
            out.append(("text", str(block["text"]).strip()))
        elif block.get("type") == "tool_use":
            out.append(
                (
                    "tool_use",
                    str(block.get("id") or ""),
                    str(block.get("name") or ""),
                    json.dumps(block.get("input") or {}, sort_keys=True),
                )
            )
    return out


def _text(text: str) -> dict[str, Any]:
    return {"type": "text", "text": text}


def _clean_content(content: Any) -> list[dict[str, Any]]:
    """Content as a block list: thinking dropped, tool names and ids mapped."""
    if isinstance(content, str):
        return [_text(content)] if content.strip() else []
    blocks: list[dict[str, Any]] = []
    for block in content or []:
        if not isinstance(block, dict) or block.get("type") not in _KEPT_BLOCK_TYPES:
            continue
        btype = block["type"]
        if btype == "text":
            if str(block.get("text") or "").strip():
                blocks.append(_text(str(block["text"])))
        elif btype == "tool_use":
            blocks.append(
                {
                    "type": "tool_use",
                    "id": safe_tool_id(str(block.get("id") or "")),
                    "name": cli_tool_name(str(block.get("name") or "")),
                    "input": block.get("input") or {},
                }
            )
        elif btype == "tool_result":
            blocks.append(
                {
                    "type": "tool_result",
                    "tool_use_id": safe_tool_id(str(block.get("tool_use_id") or "")),
                    "content": block.get("content") or "",
                    **({"is_error": True} if block.get("is_error") else {}),
                }
            )
        else:
            blocks.append({k: v for k, v in block.items() if k != "cache_control"})
    return blocks


def _merge_same_role(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    for msg in messages:
        if merged and merged[-1]["role"] == msg["role"]:
            merged[-1]["content"] = merged[-1]["content"] + msg["content"]
        else:
            merged.append({"role": msg["role"], "content": list(msg["content"])})
    return merged


def _plain_text(content: list[dict[str, Any]]) -> str | None:
    """The joined text when ``content`` holds only text blocks, else ``None``."""
    if not content or any(block.get("type") != "text" for block in content):
        return None
    return "\n\n".join(block["text"] for block in content)
