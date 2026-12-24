"""Unit tests for ``kt_claude_code.options``."""

from pathlib import Path

import pytest

from kohakuterrarium.llm.base import ToolSchema

from kt_claude_code import options as options_mod
from kt_claude_code.options import (
    DEFAULT_THINKING,
    QUIET_ENV,
    StepSettings,
    build_options,
)

SCHEMA = {"type": "object", "properties": {"city": {"type": "string"}}}


def _build(settings=None, tools=None, resume=False, prompt=None):
    return build_options(
        settings or StepSettings(model="haiku"),
        cwd="/w",
        system_prompt_path=prompt,
        session_id="sid",
        resume=resume,
        tools=tools,
    )


def test_no_builtin_tools_no_settings_and_quiet_env():
    opts = _build()
    assert opts.tools == []
    assert opts.setting_sources == []
    assert opts.strict_mcp_config is True
    assert QUIET_ENV.items() <= opts.env.items()
    assert "CLAUDE_CONFIG_DIR" not in opts.env
    # No update check, telemetry or title request on each start.
    assert opts.env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] == "1"
    assert opts.env["CLAUDE_CODE_DISABLE_TERMINAL_TITLE"] == "1"
    # The CLI must not summarize a conversation KT still holds in full.
    assert opts.env["DISABLE_AUTO_COMPACT"] == "1"
    assert opts.include_partial_messages is True
    assert opts.cwd == "/w"
    assert opts.model == "haiku"
    assert opts.thinking == DEFAULT_THINKING
    assert (opts.resume, opts.session_id) == (None, "sid")
    assert opts.mcp_servers == {} and opts.hooks is None
    assert opts.system_prompt == ""


@pytest.mark.parametrize(
    "kt_waits, own, given",
    [(True, None, "2"), (True, "7", None), (False, None, None)],
)
def test_the_cli_gives_up_early_only_where_kt_waits(monkeypatch, kt_waits, own, given):
    monkeypatch.setattr(options_mod, "KT_WAITS", kt_waits)
    monkeypatch.delenv("CLAUDE_CODE_MAX_RETRIES", raising=False)
    if own:
        monkeypatch.setenv("CLAUDE_CODE_MAX_RETRIES", own)
    assert _build().env.get("CLAUDE_CODE_MAX_RETRIES") == given


def test_system_prompt_file_resume_effort_and_cli_path():
    opts = _build(
        StepSettings(
            model="opus",
            effort="high",
            cli_path="~/bin/claude",
            thinking={"type": "disabled"},
        ),
        resume=True,
        prompt=Path("/w/system.md"),
    )
    assert opts.system_prompt == {"type": "file", "path": str(Path("/w/system.md"))}
    assert (opts.resume, opts.session_id) == ("sid", None)
    assert opts.effort == "high"
    assert opts.thinking == {"type": "disabled"}
    assert not opts.cli_path.startswith("~")


def test_unknown_effort_is_not_passed():
    assert _build(StepSettings(model="m", effort="turbo")).effort is None


def test_tools_are_registered_on_the_kt_server():
    opts = _build(tools=[ToolSchema("weather", "Weather.", SCHEMA)])
    assert set(opts.mcp_servers) == {"kt"}
    assert "PreToolUse" in opts.hooks
