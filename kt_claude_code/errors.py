"""Map Claude Code failures to KohakuTerrarium's typed errors and recovery classes.

An error whose reason is known carries it in ``refusal``, a dict that
KohakuTerrarium 3.0 turns into a heading, a way out and the CLI's own words.
"""

import re
from collections.abc import Iterable
from typing import TypeVar

from kohakuterrarium.errors import LLMNotConfiguredError
from kohakuterrarium.llm.recovery.errors import ErrorClass, classify_openai_error

from kt_claude_code.cli import login_hint, sign_in_command

E = TypeVar("E", bound=Exception)

_NOT_THE_PLAN = re.compile(r"\s*\(not your usage limit\)")
_PLAN_LIMIT = re.compile(r"\bhit your\b.*\blimit\b", re.IGNORECASE)
# What the CLI says in a 403 that is about the sign-in and not about the plan.
_SIGN_IN = ("authenticate", "/login", "oauth token")


class ClaudeCodeError(RuntimeError):
    """A failed model step, carrying the recovery class KT should apply."""

    def __init__(
        self,
        message: str,
        error_class: ErrorClass,
        status_code: int | None = None,
        *,
        transport: bool = False,
    ):
        super().__init__(message)
        # KT waits for the service after a connection that failed.
        self.transport = transport
        self.error_class = error_class
        self.status_code = status_code


def stating(exc: E, kind: str, **more: str) -> E:
    """``exc`` with its reason for KT: a ``kind``, and ``said``, ``note``, ``command``."""
    exc.refusal = {"kind": kind, **{k: v for k, v in more.items() if v}}  # type: ignore[attr-defined]
    return exc


def signed_out_error(kind: type[E] = LLMNotConfiguredError) -> E:
    """The error of a CLI that nobody is signed in to."""
    message = f"Claude Code is not signed in. {login_hint()}"
    return stating(kind(message), "sign_in", command=sign_in_command())


def missing_cli_error(exc: BaseException) -> LLMNotConfiguredError:
    """The error of a CLI that is not there."""
    message = (
        f"Claude Code CLI not found ({exc}). Install the Claude Agent SDK "
        "or set extra_body.cli_path."
    )
    return stating(LLMNotConfiguredError(message), "program", note=message)


def broken_cli_error(exc: BaseException, wrote: Iterable[str] = ()) -> ClaudeCodeError:
    """The error of a CLI that ended before it answered, with what it ``wrote``."""
    lines = str(exc).strip().splitlines()
    why = "\n".join(wrote) or (lines[0] if lines else type(exc).__name__)
    message = f"Claude Code ended at its start: {why}"
    return stating(
        ClaudeCodeError(message, ErrorClass.TRANSIENT), "program", note=message
    )


def error_from_result(
    kind: str | None,
    text: str,
    *,
    status_code: int | None = None,
    terminal_reason: str | None = None,
    plan_limit: bool = False,
    resets_at: float | None = None,
) -> Exception:
    """The exception for an error result reported by the CLI.

    ``kind`` is the SDK's ``AssistantMessage.error`` value, when present.
    ``plan_limit`` says that the allowance of the plan is used up, which comes back
    at ``resets_at``.
    """
    message = text.strip() or kind or "Claude Code returned an error"
    match kind:
        case "authentication_failed":
            said = message.lower()
            if status_code != 403 or any(words in said for words in _SIGN_IN):
                return signed_out_error()
            refused = ClaudeCodeError(message, ErrorClass.USER_ERROR, status_code)
            return stating(refused, "model", said=message)
        case "billing_error" | "oauth_org_not_allowed":
            return _refused("credit", message)
        case "model_not_found":
            return _refused("model", message)
        case "rate_limit":
            if plan_limit or _PLAN_LIMIT.search(message):
                return _used_up(message, resets_at)
            message = _NOT_THE_PLAN.sub("", message)
            return ClaudeCodeError(message, ErrorClass.RATE_LIMIT, status_code)
        case "server_error":
            return ClaudeCodeError(
                message,
                ErrorClass.SERVER,
                status_code,
                transport=status_code is None,
            )
    if terminal_reason == "blocking_limit":
        return ClaudeCodeError(message, ErrorClass.OVERFLOW, status_code)
    # An error result is a response, never a transport failure: status 0 makes
    # core classify unmatched text as UNKNOWN instead of a retryable TRANSIENT.
    probe = RuntimeError(message)
    probe.status_code = status_code or 0  # type: ignore[attr-defined]
    return ClaudeCodeError(message, classify_openai_error(probe), status_code)


def _refused(kind: str, message: str) -> LLMNotConfiguredError:
    error = LLMNotConfiguredError(f"Claude Code: {message}")
    return stating(error, kind, said=message)


def _used_up(message: str, resets_at: float | None) -> ClaudeCodeError:
    """A limit of the plan: asking again is of no use before ``resets_at``."""
    error = ClaudeCodeError(message, ErrorClass.USER_ERROR, 429)
    told = {"type": "usage_limit_reached", "message": message}
    if resets_at:
        told["resets_at"] = resets_at
    # KT reads the time out of the body, as of an answer of the service.
    error.body = {"error": told}  # type: ignore[attr-defined]
    return error


def classify(exc: BaseException) -> ErrorClass:
    """Recovery class for any exception raised during a step."""
    if isinstance(exc, ClaudeCodeError):
        return exc.error_class
    if isinstance(exc, LLMNotConfiguredError):
        return ErrorClass.USER_ERROR
    return classify_openai_error(exc)
