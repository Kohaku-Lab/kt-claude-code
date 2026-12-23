"""The session file a conversation has in the CLI's project folder.

A conversation keeps one file for as long as its provider lives. A new process
resumes that file: only what changed since the last step is written, at its end.
"""

import hashlib
import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from kohakuterrarium.utils.logging import get_logger

from kt_claude_code.workspace import Workspace

logger = get_logger(__name__)

# Entry types that make up a conversation; the CLI saves others between them.
CONVERSATION_TYPES = frozenset({"user", "assistant", "attachment"})
# Files kept per provider for conversations no process is running on.
KEPT_FILES = 3
_LONG_TEXT = 4096


@dataclass(frozen=True)
class _Kept:
    """One conversation entry in the file, from byte ``start`` to ``end``."""

    digest: str
    uuid: str
    start: int
    end: int
    unsent: bool


class SessionFile:
    """One session file and what is known to be in it."""

    def __init__(self, workspace: Workspace):
        self.session_id = workspace.new_session_id()
        # The process that reads and writes the file, while there is one.
        self.session: Any = None
        self.busy = False
        self.unwanted = False
        self._workspace = workspace
        self._ids = [self.session_id]
        self._kept: list[_Kept] = []
        self._read_to = 0
        self._after: str | None = None

    def shared(self, digests: list[str]) -> tuple[int, int]:
        """How many of ``digests`` the file starts with, and its entries for them."""
        count = used = 0
        for index, kept in enumerate(self._kept):
            if count == len(digests):
                break
            if kept.digest == digests[count]:
                count, used = count + 1, index + 1
            elif not kept.unsent:
                break
        return count, used

    def shared_bytes(self, digests: list[str]) -> int:
        used = self.shared(digests)[1]
        return self._kept[used - 1].end if used else 0

    def write(self, entries: list[dict[str, Any]], digests: list[str]) -> None:
        """Make the file hold ``entries``, keeping the part it has of them."""
        count, used = self.shared(digests)
        if not self._intact(used):
            count = used = 0
        self._kept, self._after = self._kept[:used], None
        end = self._kept[-1].end if used else 0
        parent = self._kept[-1].uuid if used else None
        path = self._workspace.session_path(self.session_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "r+b" if used else "wb") as f:
            f.seek(end)
            f.truncate()
            for entry, digest in zip(entries[count:], digests[count:]):
                entry = {**entry, "parentUuid": parent, "sessionId": self.session_id}
                line = json.dumps(entry, ensure_ascii=False).encode("utf-8") + b"\n"
                f.write(line)
                self._keep(entry, digest, end, end + len(line))
                parent, end = entry["uuid"], end + len(line)
        self._read_to = end

    def read_new(self) -> list[dict[str, Any]]:
        """The entries the CLI saved since the last read or write."""
        try:
            with open(self._workspace.session_path(self.session_id), "rb") as f:
                f.seek(self._read_to)
                lines = f.read().split(b"\n")[:-1]
        except OSError:
            return []
        entries = []
        for line in lines:
            start, self._read_to = self._read_to, self._read_to + len(line) + 1
            try:
                entry = json.loads(line)
            except ValueError:
                continue
            if isinstance(entry, dict):
                entries.append(entry)
                if entry.get("type") in CONVERSATION_TYPES and entry.get("uuid"):
                    self._keep(entry, entry_digest(entry), start, self._read_to)
        after, self._after = self._after, None
        if after is None:
            return entries
        uuids = [e.get("uuid") for e in entries]
        return entries[uuids.index(after) + 1 :] if after in uuids else []

    def follow(self, session_id: str) -> None:
        """Take over the file the CLI saves to when it chose another session id."""
        if not session_id or session_id == self.session_id:
            return
        self._workspace.claim(session_id)
        self._after = self._kept[-1].uuid if self._kept else None
        self.session_id = session_id
        self._ids.append(session_id)
        self._kept, self._read_to = [], 0

    def forget(self) -> None:
        """Trust nothing in the file any more; the next write starts it anew."""
        self._kept, self._read_to = [], 0

    def release(self) -> None:
        """The process is gone: the file waits for the next one, or is removed."""
        self.busy, self.session = False, None
        if self.unwanted:
            self.remove()

    def remove(self) -> None:
        for session_id in self._ids:
            self._workspace.cleanup(session_id, None)
        self.forget()

    def _keep(self, entry: dict[str, Any], digest: str, start: int, end: int) -> None:
        unsent = bool(entry.get("isApiErrorMessage"))
        self._kept.append(_Kept(digest, entry["uuid"], start, end, unsent))

    def _intact(self, used: int) -> bool:
        """Whether the last of ``used`` entries is still where it was."""
        if not used:
            return False
        last = self._kept[used - 1]
        try:
            with open(self._workspace.session_path(self.session_id), "rb") as f:
                f.seek(last.start)
                line = f.read(last.end - last.start)
            return line.endswith(b"\n") and json.loads(line).get("uuid") == last.uuid
        except (OSError, ValueError, AttributeError):
            return False


class SessionFiles:
    """The session files of one provider, removed when it is closed."""

    def __init__(self, workspace: Workspace):
        self._workspace = workspace
        self._files: list[SessionFile] = []

    async def take(
        self,
        entries: list[dict[str, Any]],
        vacate: Callable[[SessionFile], Awaitable[None]],
    ) -> SessionFile:
        """The file for a new process that resumes ``entries``, holding them.

        ``vacate`` ends the process of a file when that one is over. A file
        whose process stays is left alone.
        """
        digests = [entry_digest(e) for e in entries]
        file = max(self._files, key=lambda f: f.shared_bytes(digests), default=None)
        if file is not None and not file.shared_bytes(digests):
            file = None
        if file is not None and file.busy:
            await vacate(file)
            file = None if file.busy or file not in self._files else file
        if file is None:
            file = SessionFile(self._workspace)
            self._make_room()
        else:
            self._files.remove(file)
        self._files.append(file)
        file.busy = True
        try:
            self._workspace.claim(file.session_id)
            if entries:
                file.write(entries, digests)
        except BaseException:
            file.release()
            raise
        return file

    def drop(self, file: SessionFile) -> None:
        """Remove ``file``, once its process is gone when it has one."""
        if file in self._files:
            self._files.remove(file)
        file.unwanted = True
        if not file.busy:
            file.remove()

    def close(self) -> None:
        for file in list(self._files):
            self.drop(file)

    def _make_room(self) -> None:
        waiting = [f for f in self._files if not f.busy]
        for file in waiting[: max(0, len(waiting) - KEPT_FILES + 1)]:
            self.drop(file)


def entry_digest(entry: dict[str, Any]) -> str:
    """What an entry says, whatever its id and place in the file."""
    message = entry.get("message") or {}
    return digest([entry.get("type"), message.get("content"), entry.get("attachment")])


def digest(value: Any) -> str:
    """A fingerprint of JSON-like ``value``, valid within this Python process."""
    raw = json.dumps(_short(value), sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(raw.encode("utf-8", "surrogatepass")).hexdigest()


def _short(value: Any) -> Any:
    """``value`` with each long text (an image) as its length and hash."""
    if isinstance(value, str):
        long = len(value) > _LONG_TEXT
        return {"long": [len(value), hash(value)]} if long else value
    if isinstance(value, dict):
        return {key: _short(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_short(item) for item in value]
    return value
