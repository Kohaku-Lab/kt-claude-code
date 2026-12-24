"""Unit tests for ``kt_claude_code.errors``."""

import pytest

from kohakuterrarium.errors import LLMNotConfiguredError
from kohakuterrarium.llm.recovery.errors import ErrorClass

from kt_claude_code import cli
from kt_claude_code.errors import ClaudeCodeError, classify, error_from_result


@pytest.mark.parametrize(
    "kind, text, expected",
    [
        ("rate_limit", "slow down", ErrorClass.RATE_LIMIT),
        ("rate_limit", "You've hit your 5-hour limit", ErrorClass.USER_ERROR),
        ("server_error", "overloaded", ErrorClass.SERVER),
        ("invalid_request", "Prompt is too long", ErrorClass.OVERFLOW),
        ("unknown", "connection reset by peer", ErrorClass.TRANSIENT),
        (None, "something odd", ErrorClass.UNKNOWN),
    ],
)
def test_recoverable_kinds(kind, text, expected):
    err = error_from_result(kind, text)
    assert isinstance(err, ClaudeCodeError)
    assert err.error_class is expected
    assert str(err) == text


def test_blocking_limit_is_overflow_whatever_the_text():
    err = error_from_result("invalid_request", "", terminal_reason="blocking_limit")
    assert err.error_class is ErrorClass.OVERFLOW


@pytest.mark.parametrize(
    "kind", ["authentication_failed", "billing_error", "model_not_found"]
)
def test_setup_problems_are_configuration_errors(kind):
    err = error_from_result(kind, "details here")
    assert isinstance(err, LLMNotConfiguredError)
    assert classify(err) is ErrorClass.USER_ERROR


@pytest.mark.parametrize(
    "kind, status, text, told",
    [
        ("authentication_failed", None, "Not logged in · Please run /login", "sign_in"),
        ("authentication_failed", 401, "Please run /login", "sign_in"),
        (
            "authentication_failed",
            403,
            "Failed to authenticate. OAuth token has been revoked.",
            "sign_in",
        ),
        ("oauth_org_not_allowed", 403, "your plan has ended", "credit"),
        ("billing_error", 400, "Credit balance is too low", "credit"),
        ("model_not_found", 404, "no such model", "model"),
    ],
)
def test_the_reason_is_stated_for_kt(kind, status, text, told):
    refusal = error_from_result(kind, text, status_code=status).refusal
    assert refusal["kind"] == told
    # "/login" is a command of KT too, so the CLI's own words are left out there.
    assert refusal.get("said", "") == ("" if told == "sign_in" else text)
    assert ("command" in refusal) is (told == "sign_in")


def test_a_refusal_for_the_plan_is_not_a_missing_sign_in():
    text = "API Error: 403 Your plan does not include access to this model."
    err = error_from_result("authentication_failed", text, status_code=403)
    assert (str(err), err.status_code) == (text, 403)
    assert err.refusal == {"kind": "model", "said": text}
    assert classify(err) is ErrorClass.USER_ERROR


def test_a_busy_server_is_not_a_used_up_limit():
    text = "Server is temporarily limiting requests (not your usage limit) · Wait."
    err = error_from_result("rate_limit", text, status_code=429)
    assert "usage limit" not in str(err) and str(err).endswith("requests · Wait.")
    assert classify(err) is ErrorClass.RATE_LIMIT


def test_the_command_to_sign_in_runs_without_a_claude_on_the_path(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(cli.shutil, "which", lambda name: "/usr/bin/claude")
    assert cli.sign_in_command() == "claude auth login"
    monkeypatch.setattr(cli.shutil, "which", lambda name: None)
    monkeypatch.setattr(cli, "bundled_cli", lambda: tmp_path / "claude")
    assert cli.sign_in_command().endswith(f"{tmp_path / 'claude'} auth login")
    spaced = tmp_path / "with space" / "claude"
    monkeypatch.setattr(cli, "bundled_cli", lambda: spaced)
    assert cli.sign_in_command().endswith(f'"{spaced}" auth login')


def test_classify_other_exceptions_with_core_rules():
    assert classify(TimeoutError()) is ErrorClass.TRANSIENT
    assert classify(ClaudeCodeError("x", ErrorClass.SERVER)) is ErrorClass.SERVER
