"""Unit tests for ``kt_claude_code.doctor`` using a stand-in CLI script."""

import json
import stat
import sys

import pytest

from kt_claude_code.cli import find_cli
from kt_claude_code.doctor import login_status
from kt_claude_code.provider import ClaudeCodeProvider


def _fake_cli(tmp_path, stdout: str):
    """A command that prints ``stdout``, whatever it is asked."""
    answer = tmp_path / "answer.txt"
    answer.write_text(stdout + "\n", encoding="utf-8")
    windows = sys.platform == "win32"
    script = tmp_path / ("claude.cmd" if windows else "claude")
    script.write_text(
        f'@type "{answer}"\n' if windows else f'#!/bin/sh\ncat "{answer}"\n',
        encoding="utf-8",
    )
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return script


def test_signed_in_status_line_names_method_and_plan(tmp_path):
    status = {
        "loggedIn": True,
        "authMethod": "claude.ai",
        "subscriptionType": "max",
        "email": "someone@example.com",
    }
    cli = _fake_cli(tmp_path, json.dumps(status))
    line = login_status(str(cli))
    assert "signed in via claude.ai (max)" in line
    assert "someone@example.com" not in line


def test_not_signed_in_raises_with_login_hint(tmp_path):
    cli = _fake_cli(tmp_path, json.dumps({"loggedIn": False}))
    with pytest.raises(RuntimeError, match="auth login") as told:
        login_status(str(cli))
    assert told.value.refusal["kind"] == "sign_in"


@pytest.mark.parametrize("answer", ["", "error: unknown command 'auth'"])
def test_a_cli_without_a_status_may_be_too_old_and_is_not_signed_out(tmp_path, answer):
    cli = _fake_cli(tmp_path, answer)
    with pytest.raises(RuntimeError, match="too old") as told:
        login_status(str(cli))
    assert told.value.refusal["kind"] == "program" and answer in str(told.value)


def test_missing_cli(tmp_path):
    assert find_cli(str(tmp_path / "nope")) is None
    with pytest.raises(RuntimeError, match="not found"):
        login_status(str(tmp_path / "nope"))


def test_bundled_cli_is_found_by_default():
    assert find_cli() is not None


def test_provider_doctor_uses_login_status(monkeypatch):
    monkeypatch.setattr("kt_claude_code.provider.login_status", lambda: "ok line")
    assert ClaudeCodeProvider.doctor() == "ok line"
