"""KohakuTerrarium LLM provider that runs each step through local Claude Code.

Every ``chat()`` call is stateless: the CLI is brought to KT's history and runs
one model step on it. A CLI process may stay running for the next step of the
same conversation (see :mod:`kt_claude_code.live`); any other step starts a new
one, which resumes the conversation's session file (see
:mod:`kt_claude_code.session_file`). KT keeps running every tool; the CLI never
executes one.
"""

import asyncio
import weakref
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import aclosing, asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from claude_agent_sdk import ClaudeSDKClient, CLINotFoundError, ProcessError, query
from claude_agent_sdk._cli_version import __cli_version__

from kohakuterrarium.llm.base import (
    BaseLLMProvider,
    ChatResponse,
    LLMConfig,
    OverflowRecoveryState,
    ToolSchema,
)
from kohakuterrarium.llm.recovery.errors import RetryPolicy, backoff_delay
from kohakuterrarium.llm.stream.replay import ReplayFilter
from kohakuterrarium.utils.logging import get_logger

from kt_claude_code.beginning import Beginning, Known, known_after
from kt_claude_code.discovery import list_models
from kt_claude_code.doctor import login_status
from kt_claude_code.errors import broken_cli_error, classify, missing_cli_error
from kt_claude_code.live import (
    DEFAULT_KEEP_ALIVE,
    DEFAULT_MAX_IDLE,
    Held,
    LiveSession,
    SessionPool,
)
from kt_claude_code.options import FOLDER_NOTE, StepSettings, build_options
from kt_claude_code.session_file import SessionFile, SessionFiles
from kt_claude_code.signs import Tries
from kt_claude_code.stream import StepStream
from kt_claude_code.transcript import (
    CONTINUE_PROMPT,
    TURN_KEY,
    TranscriptPlan,
    conversation,
    plan_transcript,
    record_turn,
    recorded_turns,
    reply_signature,
    safe_tool_id,
    transcript_entries,
    unsent_reply,
    with_note,
)
from kt_claude_code.workspace import Workspace

logger = get_logger(__name__)

DEFAULT_MODEL = "sonnet"
DEFAULT_CONCURRENCY = 4
# How long to let the CLI finish writing its session after the result.
DRAIN_SECONDS = 5.0
# How long a new process waits for the one before to let go of their file.
HANDOVER_SECONDS = 1.0

# One semaphore per (event loop, concurrency limit), shared by every provider.
_SLOTS: (
    "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, dict[int, asyncio.Semaphore]]"
) = weakref.WeakKeyDictionary()
# Live-session pools per event loop, keyed by (workspace, keep_alive, max_idle).
_POOLS: (
    "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, dict[tuple, SessionPool]]"
) = weakref.WeakKeyDictionary()


class _StaleSession(Exception):
    """A parked CLI process that failed before answering; a fresh one may work."""


@dataclass(frozen=True)
class _Telling:
    """What the model knows after a step, and what the step tells it."""

    known: Known
    note: str = ""
    # Whether the history does not hold the turn the conversation began with.
    begins: bool = False

    @property
    def beginning(self) -> Beginning:
        return self.known.beginning


class ClaudeCodeProvider(BaseLLMProvider):
    """Stateless KT provider backed by the Claude Agent SDK and its CLI."""

    provider_name = "claude-code"

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        *,
        effort: str | None = None,
        thinking: dict[str, Any] | None = None,
        cli_path: str | None = None,
        max_concurrency: int = DEFAULT_CONCURRENCY,
        retry_policy: RetryPolicy | dict[str, Any] | None = None,
        keep_alive: float = DEFAULT_KEEP_ALIVE,
        max_idle_sessions: int = DEFAULT_MAX_IDLE,
        workspace: Workspace | None = None,
        query_fn: Callable[..., AsyncIterator[Any]] | None = None,
        client_factory: Callable[[Any], Any] | None = None,
    ):
        super().__init__(LLMConfig(model=model, retry_policy=retry_policy))
        self.settings = StepSettings(
            model=model, effort=effort, thinking=thinking, cli_path=cli_path
        )
        self.max_concurrency = max(1, int(max_concurrency))
        self.keep_alive = max(0.0, float(keep_alive))
        self.max_idle_sessions = max(0, int(max_idle_sessions))
        self._retry_policy = RetryPolicy.from_value(retry_policy)
        self._workspace = workspace or Workspace()
        self._query = query_fn or query
        self._client_factory = client_factory or ClaudeSDKClient
        self._last_usage: dict[str, int] = {}
        self._last_assistant_extra_fields: dict[str, Any] = {}
        # The seconds the CLI's cache lasts, once an answer told it.
        self._cache_lasts: float | None = None
        self._workspace.sweep()
        self._reset_fork_state()

    def _reset_fork_state(self) -> None:
        """Session files of its own, removed at the latest when the provider goes."""
        self._files = SessionFiles(self._workspace)
        weakref.finalize(self, self._files.close)

    @classmethod
    def from_profile(cls, profile: Any) -> "ClaudeCodeProvider":
        """Build from a resolved KT profile (model, effort, ``extra_body`` options)."""
        extra = dict(getattr(profile, "extra_body", None) or {})
        return cls(
            model=profile.model or DEFAULT_MODEL,
            effort=getattr(profile, "reasoning_effort", "") or None,
            thinking=extra.get("thinking"),
            cli_path=extra.get("cli_path"),
            max_concurrency=extra.get("max_concurrency", DEFAULT_CONCURRENCY),
            retry_policy=getattr(profile, "retry_policy", None),
            keep_alive=extra.get("keep_alive", DEFAULT_KEEP_ALIVE),
            max_idle_sessions=extra.get("max_idle_sessions", DEFAULT_MAX_IDLE),
        )

    @classmethod
    def doctor(cls) -> str:
        """One-line Claude Code status for ``kt doctor``; raises when unusable."""
        return login_status()

    @classmethod
    async def discover_models(cls, backend: Any) -> list[Any]:
        """The models the signed-in CLI offers, for KT's provider-models list."""
        return await list_models(Workspace().cwd)

    def cache_promise(self) -> float | None:
        """Seconds a conversation stays in the cache; None before an answer told it."""
        return self._cache_lasts

    def cache_lifetime(self) -> float:
        """Seconds after which nothing of a conversation is cached any more."""
        return self._cache_lasts or super().cache_lifetime()

    def with_model(self, name: str) -> "ClaudeCodeProvider":
        """A sibling provider for another model, same settings and workspace."""
        if not name or name == self.settings.model:
            return self
        return ClaudeCodeProvider(
            model=name,
            effort=self.settings.effort,
            thinking=self.settings.thinking,
            cli_path=self.settings.cli_path,
            max_concurrency=self.max_concurrency,
            retry_policy=self._retry_policy,
            keep_alive=self.keep_alive,
            max_idle_sessions=self.max_idle_sessions,
            workspace=self._workspace,
            query_fn=self._query,
            client_factory=self._client_factory,
        )

    async def close(self) -> None:
        """Stop the CLI processes this provider left running, and remove its files."""
        pool = self._pool(create=False)
        if pool is not None:
            await pool.close_owned(self)
        self._files.close()

    def _pool(self, *, create: bool = True) -> SessionPool | None:
        """This loop's pool of live sessions; ``None`` when keep-alive is off."""
        if self.keep_alive <= 0 or self.max_idle_sessions <= 0:
            return None
        per_loop = _POOLS.get(asyncio.get_running_loop())
        if per_loop is None:
            if not create:
                return None
            per_loop = _POOLS.setdefault(asyncio.get_running_loop(), {})
        key = (self._workspace.cwd, self.keep_alive, self.max_idle_sessions)
        if key not in per_loop and create:
            per_loop[key] = SessionPool(
                keep_alive=self.keep_alive,
                max_idle=self.max_idle_sessions,
            )
        return per_loop.get(key)

    @asynccontextmanager
    async def _slot(self):
        per_loop = _SLOTS.setdefault(asyncio.get_running_loop(), {})
        semaphore = per_loop.setdefault(
            self.max_concurrency, asyncio.Semaphore(self.max_concurrency)
        )
        async with semaphore:
            yield

    async def _stream_chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[ToolSchema] | None = None,
        provider_native_tools: list[Any] | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[str]:
        """Stream one step with KT's retry and context-recovery policy."""
        current = messages
        attempt = 0
        tries = Tries(self._retry_policy.max_retries)
        overflow = OverflowRecoveryState()
        replay = ReplayFilter()
        while True:
            replay.begin_attempt()
            try:
                async with aclosing(self._one_step(current, tools, tries)) as step:
                    async for chunk in step:
                        if text := replay.feed(chunk):
                            yield text
                return
            except Exception as exc:
                cls = classify(exc)
                replacement = await self._recover_context(cls, exc, current, overflow)
                if replacement is not None:
                    current = replacement
                    continue
                if (
                    cls in self._retry_policy.retry_classes
                    and attempt < self._retry_policy.max_retries
                ):
                    attempt += 1
                    delay = backoff_delay(attempt, self._retry_policy)
                    logger.warning(
                        "provider_retry",
                        attempt=attempt,
                        error_class=cls.value,
                        delay=delay,
                        error=str(exc),
                    )
                    tries.step()
                    await asyncio.sleep(delay)
                    continue
                raise

    async def _one_step(
        self,
        messages: list[dict[str, Any]],
        tools: list[ToolSchema] | None,
        tries: Tries,
    ) -> AsyncIterator[str]:
        """One model step on a live CLI process when one can continue, else a new one."""
        self._last_tool_calls = []
        self._last_usage = {}
        self._last_assistant_extra_fields = {}
        system, body = conversation(messages)
        telling = self._telling(messages, system, body, tools)
        pool = self._pool()
        if pool is None:
            async with aclosing(self._oneshot_step(messages, telling, tries)) as step:
                async for text in step:
                    yield text
            return
        key = (self.settings, self._workspace.cwd, telling.beginning)
        leased = pool.lease(key, body)
        if leased is not None:
            session, prompt = leased
            told = session.known.told(self.settings.model, system, tools, body)
            held = _Telling(*told, begins=telling.begins) if told else telling
            try:
                async with aclosing(
                    self._session_step(pool, session, prompt, body, held, tries)
                ) as step:
                    async for text in step:
                        yield text
                return
            except _StaleSession as exc:
                logger.debug("Parked Claude Code process failed", error=str(exc))
        async with aclosing(
            self._fresh_step(pool, key, messages, body, telling, tries)
        ) as step:
            async for text in step:
                yield text

    def _telling(
        self,
        messages: list[dict[str, Any]],
        system: str,
        body: list[dict[str, Any]],
        tools: list[ToolSchema] | None,
    ) -> _Telling:
        """Go on with the beginning the history has, or begin anew."""
        model = self.settings.model
        known = known_after(recorded_turns(messages))
        told = known.told(model, system, tools, body) if known else None
        if told is None:
            return _Telling(Known.start(model, system, tools), begins=True)
        return _Telling(*told)

    async def _fresh_step(
        self,
        pool: SessionPool,
        key: tuple[Any, ...],
        messages: list[dict[str, Any]],
        body: list[dict[str, Any]],
        telling: _Telling,
        tries: Tries,
    ) -> AsyncIterator[str]:
        """Start a CLI on KT's history; it stays parked when it can continue."""
        plan = _plan(messages, telling)

        async def vacate(file: SessionFile) -> None:
            old = file.session
            if old is None:
                return
            pool.retire(key, body, old)
            if old.closing is not None:
                await asyncio.wait({old.closing}, timeout=HANDOVER_SECONDS)
                if file.busy:
                    self._files.drop(file)

        file, prompt_path = await self._step_files(plan, telling, vacate)
        options = self._options(plan, telling, file, prompt_path)
        session = LiveSession(
            self._client_factory(options),
            key,
            file=file,
            prompt_path=prompt_path,
            owner=self,
        )
        try:
            async with self._slot():
                await session.client.connect()
        except CLINotFoundError as exc:
            pool.discard(session)
            raise missing_cli_error(exc) from exc
        except ProcessError as exc:
            pool.discard(session)
            raise broken_cli_error(exc, options.stderr.last) from exc
        except BaseException:
            pool.discard(session)
            raise
        continues = bool(body) and body[-1]["role"] == "user"
        async with aclosing(
            self._session_step(
                pool, session, plan.prompt, body, telling, tries, reuse=continues
            )
        ) as step:
            async for text in step:
                yield text

    async def _session_step(
        self,
        pool: SessionPool,
        session: LiveSession,
        prompt: str | list[dict[str, Any]],
        body: list[dict[str, Any]],
        telling: _Telling,
        tries: Tries,
        *,
        reuse: bool = True,
    ) -> AsyncIterator[str]:
        """Send ``prompt`` to a connected CLI, then park or close it."""
        names = _names(telling)
        state = StepStream(tries)
        started = False
        completed = False
        try:
            async with self._slot():
                async with aclosing(
                    session.exchange(with_note(prompt, telling.note))
                ) as stream:
                    try:
                        async for msg in stream:
                            started = True
                            text = state.feed(msg)
                            await state.report()
                            if text:
                                yield text
                            if state.done:
                                break
                    except Exception as exc:
                        if not started and session.held is not None:
                            raise _StaleSession(str(exc)) from exc
                        raise
            if not state.done:
                if not started and session.held is not None:
                    raise _StaleSession("Claude Code exited while parked")
                raise RuntimeError("Claude Code exited before finishing the step")
            completed = bool(state.session_id) and not state.cli_compacted_from
            self._finish_step(state, prompt, _recorded(session.file, state), telling)
            session.known = telling.known
            # Of parallel calls the CLI answers all but the first itself, with
            # an error asking the model to repeat them, and ignores a later
            # result for those. Only a new process can be given KT's results.
            # It also refuses to resume a call to a tool it does not have.
            calls = self._last_tool_calls
            resumable = len(calls) <= 1 and all(c.name in names for c in calls)
            if completed and reuse and resumable:
                blocks = state.content_blocks()
                pending = frozenset(safe_tool_id(c.id) for c in self._last_tool_calls)
                session.held = Held.of(body, reply_signature(blocks), pending)
                pool.park(session)
            else:
                completed = False
        finally:
            session.file.follow(state.session_id)
            if not completed:
                pool.discard(session)

    async def _step_files(
        self,
        plan: TranscriptPlan,
        telling: _Telling,
        vacate: Callable[[SessionFile], Awaitable[None]],
    ) -> tuple[SessionFile, Path | None]:
        """The session file for a new process, holding ``plan``'s history, and
        the system prompt file (``None`` without a system prompt)."""
        system, names = telling.beginning.system, _names(telling)
        entries: list[dict[str, Any]] = []
        if plan.history:
            entries = transcript_entries(
                plan.history,
                cwd=self._workspace.cwd,
                version=__cli_version__,
                model=self.settings.model,
                turns=plan.turns,
                defer_calls=bool(names),
                tool_names=names,
            )
            if plan.prompt == CONTINUE_PROMPT and entries[-1]["type"] == "user":
                entries.append(unsent_reply(entries[-1]))
        file = await self._files.take(entries, vacate)
        if not system:
            return file, None
        try:
            text = f"{system}\n\n{FOLDER_NOTE}"
            return file, self._workspace.write_system_prompt(text)
        except OSError:
            file.release()
            raise

    def _options(
        self,
        plan: TranscriptPlan,
        telling: _Telling,
        file: SessionFile,
        prompt_path: Path | None,
    ) -> Any:
        return build_options(
            self.settings,
            cwd=self._workspace.cwd,
            system_prompt_path=prompt_path,
            session_id=file.session_id,
            resume=bool(plan.history),
            tools=telling.beginning.offered(),
        )

    def _finish_step(
        self,
        state: StepStream,
        prompt: str | list[dict[str, Any]],
        recorded: list[dict[str, Any]],
        telling: _Telling,
    ) -> None:
        """Publish the step's calls, usage and assistant fields to KT."""
        if state.cli_compacted_from:
            logger.warning(
                "Claude Code compacted the context itself; KT should compact next",
                prompt_tokens=state.cli_compacted_from,
            )
        calls, usage, fields = state.results()
        self._last_tool_calls = calls
        self._last_usage = usage
        self._cache_lasts = state.cache_lasts or self._cache_lasts
        turn = record_turn(
            prompt,
            recorded,
            known=telling.known,
            note=telling.note,
            begins=telling.begins,
        )
        if turn is not None:
            fields = {**fields, TURN_KEY: turn}
        self._last_assistant_extra_fields = fields

    async def _oneshot_step(
        self, messages: list[dict[str, Any]], telling: _Telling, tries: Tries
    ) -> AsyncIterator[str]:
        """One step on a CLI that exits after it (``keep_alive`` 0)."""
        plan = _plan(messages, telling)

        async def vacate(file: SessionFile) -> None:
            """Another step is running on the file; it stays with that one."""

        file, prompt_path = await self._step_files(plan, telling, vacate)
        state = StepStream(tries)
        try:
            options = self._options(plan, telling, file, prompt_path)
            async with self._slot():
                prompt = with_note(plan.prompt, telling.note)
                if isinstance(prompt, list):
                    prompt = _user_message(prompt, file.session_id)
                stream = self._query(prompt=prompt, options=options)
                try:
                    try:
                        async for msg in stream:
                            text = state.feed(msg)
                            await state.report()
                            if text:
                                yield text
                            if state.done:
                                break
                    except Exception:
                        if state.session_id:
                            await _drain(stream)
                        raise
                    if state.session_id:
                        await _drain(stream)
                finally:
                    await stream.aclose()
            recorded = _recorded(file, state)
        except CLINotFoundError as exc:
            raise missing_cli_error(exc) from exc
        except ProcessError as exc:
            if state.blocks:
                raise
            raise broken_cli_error(exc, options.stderr.last) from exc
        finally:
            self._workspace.cleanup(None, prompt_path)
            file.follow(state.session_id)
            file.release()
        self._finish_step(state, plan.prompt, recorded, telling)

    async def _complete_chat(
        self, messages: list[dict[str, Any]], **kwargs: Any
    ) -> ChatResponse:
        """Run one step without tools and return its full text."""
        parts = [chunk async for chunk in self._stream_chat(messages)]
        return ChatResponse(
            content="".join(parts),
            finish_reason="stop",
            usage=dict(self._last_usage),
            model=self.settings.model,
        )


def _recorded(file: SessionFile, state: StepStream) -> list[dict[str, Any]]:
    """What the CLI saved for a finished step; nothing once it compacted."""
    if not state.session_id:
        return []
    file.follow(state.session_id)
    if state.cli_compacted_from:
        file.forget()
        return []
    return file.read_new()


def _plan(messages: list[dict[str, Any]], telling: _Telling) -> TranscriptPlan:
    """KT's history for a new process that goes on with ``telling``."""
    names = _names(telling)
    return plan_transcript(
        messages,
        defer_calls=bool(names),
        tool_names=names,
        beginning=None if telling.begins else telling.beginning.id,
    )


def _names(telling: _Telling) -> frozenset[str]:
    """The KT names of the tools a step lists."""
    return frozenset(name for name, _, _ in telling.beginning.tools)


async def _user_message(
    content: list[dict[str, Any]], session_id: str
) -> AsyncIterator[dict[str, Any]]:
    """``content`` as the single stream-json user message of a step."""
    yield {
        "type": "user",
        "message": {"role": "user", "content": content},
        "parent_tool_use_id": None,
        "session_id": session_id,
    }


async def _drain(stream: AsyncIterator[Any]) -> None:
    """Read what is left so the CLI exits after saving, within a time limit."""

    async def consume() -> None:
        async for _ in stream:
            pass

    try:
        await asyncio.wait_for(consume(), DRAIN_SECONDS)
    except asyncio.TimeoutError:
        logger.debug("Claude Code did not exit in time after its result")
    except Exception as exc:
        logger.debug("Claude Code failed while exiting", error=str(exc))
