"""Build the ``ClaudeAgentOptions`` for one stateless model step."""

import importlib.util
import os
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from claude_agent_sdk import ClaudeAgentOptions

from kohakuterrarium.llm.base import ToolSchema
from kohakuterrarium.utils.logging import get_logger

from kt_claude_code.tool_bridge import SERVER_NAME, build_mcp_server, defer_hooks

logger = get_logger(__name__)

# How much of its stderr an error of a CLI that ended at once shows.
STDERR_KEPT = 4
STDERR_CHARS = 300
EFFORT_LEVELS = ("low", "medium", "high", "xhigh", "max")
DEFAULT_THINKING: dict[str, Any] = {"type": "adaptive", "display": "summarized"}
# Keep the CLI from adding its own memory, CLAUDE.md, attachments or connectors,
# and from update checks, telemetry and session-title requests on every start.
# KT alone compacts the conversation, so the CLI's own compaction is off.
QUIET_ENV = {
    "DISABLE_AUTO_COMPACT": "1",
    "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1",
    "CLAUDE_CODE_DISABLE_CLAUDE_MDS": "1",
    "CLAUDE_CODE_DISABLE_ATTACHMENTS": "1",
    "ENABLE_CLAUDEAI_MCP_SERVERS": "false",
    "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
    "CLAUDE_CODE_DISABLE_TERMINAL_TITLE": "1",
}
# How often the CLI asks a silent service again; two also cover a renewed sign-in.
RETRIES = "CLAUDE_CODE_MAX_RETRIES"
CLI_RETRIES = "2"
KT_WAITS = importlib.util.find_spec("kohakuterrarium.llm.recovery.outage") is not None

# The CLI puts a note "# Environment" into every conversation, with its own folder.
FOLDER_NOTE = (
    'The "Primary working directory" of the "# Environment" note belongs to the '
    "program that carries this conversation. It is not your working folder: your "
    "tools start in the one KohakuTerrarium gave them."
)

# The API holds back an argument until it is whole without it.
PIECES = "CLAUDE_CODE_ENABLE_FINE_GRAINED_TOOL_STREAMING"


def cli_env() -> dict[str, str]:
    """What the CLI's environment gets on top of KT's own.

    A KT that waits for a silent service itself shows the wait to the user, so
    the CLI gives up early. A long tool call arrives in pieces while it is written.
    What the user set stays.
    """
    env = dict(QUIET_ENV)
    if KT_WAITS and RETRIES not in os.environ:
        env[RETRIES] = CLI_RETRIES
    if PIECES not in os.environ:
        env[PIECES] = "1"
    return env


class Stderr:
    """Sends what a CLI writes to stderr to the log and keeps the last lines."""

    def __init__(self) -> None:
        self.last: deque[str] = deque(maxlen=STDERR_KEPT)

    def __call__(self, line: str) -> None:
        logger.info("Claude Code wrote to stderr", line=line)
        if line.strip():
            self.last.append(line.strip()[:STDERR_CHARS])


@dataclass(frozen=True)
class StepSettings:
    """Per-provider settings that stay fixed across steps."""

    model: str
    effort: str | None = None
    thinking: dict[str, Any] | None = None
    cli_path: str | None = None


def build_options(
    settings: StepSettings,
    *,
    cwd: str,
    system_prompt_path: Path | None,
    session_id: str,
    resume: bool,
    tools: list[ToolSchema] | None,
) -> ClaudeAgentOptions:
    """Options for one step: no built-in tools, KT tools deferred, KT prompt."""
    kwargs: dict[str, Any] = {
        "tools": [],
        "setting_sources": [],
        "strict_mcp_config": True,
        "cwd": cwd,
        "env": cli_env(),
        "stderr": Stderr(),
        "include_partial_messages": True,
        "model": settings.model,
        "thinking": settings.thinking or DEFAULT_THINKING,
        "extra_args": {"exclude-dynamic-system-prompt-sections": None},
        "system_prompt": (
            {"type": "file", "path": str(system_prompt_path)}
            if system_prompt_path is not None
            else ""
        ),
    }
    if settings.effort in EFFORT_LEVELS:
        kwargs["effort"] = settings.effort
    if settings.cli_path:
        kwargs["cli_path"] = os.path.expanduser(settings.cli_path)
    kwargs["resume" if resume else "session_id"] = session_id
    if tools:
        kwargs["mcp_servers"] = {SERVER_NAME: build_mcp_server(tools)}
        kwargs["hooks"] = defer_hooks()
    return ClaudeAgentOptions(**kwargs)
