"""The Claude Code program this package runs, and the command that signs in to it."""

import os
import shutil
import sys
from pathlib import Path

import claude_agent_sdk

SIGN_IN = "auth login"


def find_cli(cli_path: str | None = None) -> Path | None:
    """The CLI the SDK would run: an explicit path, the bundled one, or PATH."""
    if cli_path:
        path = Path(os.path.expanduser(cli_path))
        return path if path.exists() else None
    if bundled := bundled_cli():
        return bundled
    found = shutil.which("claude")
    return Path(found) if found else None


def bundled_cli() -> Path | None:
    """The CLI that came with the SDK, if it did."""
    folder = Path(claude_agent_sdk.__file__).parent / "_bundled"
    names = ("claude", "claude.exe")
    return next((folder / name for name in names if (folder / name).exists()), None)


def sign_in_command() -> str:
    """What to run in a terminal; the bundled CLI by its path without a ``claude``."""
    cli = None if shutil.which("claude") else bundled_cli()
    if cli is None:
        return f"claude {SIGN_IN}"
    if " " not in str(cli):
        return f"{cli} {SIGN_IN}"
    # PowerShell runs a quoted path only after "&".
    call = "& " if sys.platform == "win32" else ""
    return f'{call}"{cli}" {SIGN_IN}'


def login_hint() -> str:
    """One sentence on how to sign in."""
    return f"Sign in with `{sign_in_command()}` in a terminal."
