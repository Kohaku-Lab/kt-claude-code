"""Where the files the CLI reads are: sessions and system prompts.

All files live under one KT-owned working directory, so they never mix with
the user's own Claude Code projects.
"""

import os
import time
import uuid
from pathlib import Path

from claude_agent_sdk import project_key_for_directory

from kohakuterrarium.utils.config_dir import config_dir
from kohakuterrarium.utils.logging import get_logger

logger = get_logger(__name__)

STALE_SECONDS = 3600
# A session waits for the next step of its conversation, so it may be older.
STALE_SESSION_SECONDS = 24 * 3600


def claude_projects_dir() -> Path:
    """The CLI's projects directory, honouring a user-set ``CLAUDE_CONFIG_DIR``."""
    base = os.environ.get("CLAUDE_CONFIG_DIR")
    return (Path(base) if base else Path.home() / ".claude") / "projects"


class Workspace:
    """Writes and removes the files of one or more concurrent calls."""

    def __init__(self, root: Path | None = None):
        self.root = (root or config_dir() / "claude-code" / "workspace").resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    @property
    def cwd(self) -> str:
        """The working directory passed to the CLI."""
        return str(self.root)

    @property
    def project_dir(self) -> Path:
        """Where the CLI looks for transcripts of :attr:`cwd`."""
        return claude_projects_dir() / project_key_for_directory(self.root)

    def new_session_id(self) -> str:
        return str(uuid.uuid4())

    def session_path(self, session_id: str) -> Path:
        """Where the CLI reads and saves the session ``session_id``."""
        return self.project_dir / f"{session_id}.jsonl"

    def claim(self, session_id: str) -> None:
        """Note ``session_id`` as a session of KT's own, for :meth:`sweep`."""
        self._claims.mkdir(exist_ok=True)
        (self._claims / session_id).touch()

    @property
    def _claims(self) -> Path:
        return self.root / "sessions"

    def write_system_prompt(self, text: str) -> Path:
        """Write the system prompt to a unique file; returns its path."""
        path = self.root / f"system-{uuid.uuid4().hex}.md"
        path.write_text(text, encoding="utf-8", newline="\n")
        return path

    def cleanup(self, session_id: str | None, prompt_path: Path | None) -> None:
        """Remove one session (and any sidecar dir) and prompt file of KT's own.

        A file that cannot be removed now is left to :meth:`sweep`.
        """
        try:
            if prompt_path is not None:
                prompt_path.unlink(missing_ok=True)
            if session_id is None:
                return
            self.session_path(session_id).unlink(missing_ok=True)
            sidecar = self.project_dir / session_id
            if sidecar.is_dir():
                for child in sorted(sidecar.rglob("*"), reverse=True):
                    child.rmdir() if child.is_dir() else child.unlink(missing_ok=True)
                sidecar.rmdir()
            (self._claims / session_id).unlink(missing_ok=True)
        except OSError as exc:
            logger.debug("A Claude Code session file stays", error=str(exc))

    def sweep(self) -> int:
        """Remove KT's own files a crashed run left behind.

        Only sessions noted by :meth:`claim` count; other files in the CLI's
        project folder are never touched.
        """
        now = time.time()
        removed = 0
        for path in self.root.glob("system-*.md"):
            if _age(path, now) > STALE_SECONDS:
                self.cleanup(None, path)
                removed += 1
        for claim in self._claims.glob("*"):
            path = self.session_path(claim.name)
            if _age(path if path.exists() else claim, now) > STALE_SESSION_SECONDS:
                self.cleanup(claim.name, None)
                removed += 1
        return removed


def _age(path: Path, now: float) -> float:
    """Seconds since ``path`` was written; 0 when that cannot be told."""
    try:
        return now - path.stat().st_mtime
    except OSError:
        return 0.0
