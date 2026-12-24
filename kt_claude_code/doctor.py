"""Read-only Claude Code status: which CLI runs, and whether it is signed in.

Only the CLI's own ``auth status`` output is read; no credential is touched.
"""

import json
import subprocess
from pathlib import Path

from claude_agent_sdk._cli_version import __cli_version__

from kt_claude_code.cli import bundled_cli, find_cli
from kt_claude_code.errors import signed_out_error, stating

STATUS_TIMEOUT = 30


def login_status(cli_path: str | None = None) -> str:
    """``"<cli> <version>, signed in via <method> (<plan>)"``; raises if unusable."""
    cli = find_cli(cli_path)
    if cli is None:
        raise _unusable("Claude Code CLI not found")
    proc = _run(cli, "auth", "status", "--json")
    try:
        status = json.loads(proc.stdout)
        signed_in = status.get("loggedIn")
    except (ValueError, AttributeError) as exc:
        said = " ".join((proc.stderr or proc.stdout).split())[:300]
        raise _unusable(
            f"{cli} does not answer `auth status`, so it may be too old: {said}"
        ) from exc
    if not signed_in:
        raise signed_out_error(RuntimeError)
    method = status.get("authMethod") or "unknown"
    plan = status.get("subscriptionType")
    detail = f"{method} ({plan})" if plan else method
    return f"Claude Code {_version(cli)} at {cli}, signed in via {detail}"


def _run(cli: Path, *args: str) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            [str(cli), *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=STATUS_TIMEOUT,
            check=False,
            stdin=subprocess.DEVNULL,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise _unusable(f"{cli} does not run: {exc}") from exc


def _version(cli: Path) -> str:
    """The version of ``cli``; the one that came with the SDK is known."""
    if cli == bundled_cli():
        return __cli_version__
    words = _run(cli, "--version").stdout.split()
    return words[0] if words else "(unknown version)"


def _unusable(message: str) -> RuntimeError:
    return stating(RuntimeError(message), "program", note=message)
