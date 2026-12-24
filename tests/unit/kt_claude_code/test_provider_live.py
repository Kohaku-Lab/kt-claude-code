"""Unit tests for ``kt_claude_code.provider`` keeping CLI processes alive."""

import asyncio

import pytest
from claude_agent_sdk import CLINotFoundError, ProcessError, SystemMessage

from kohakuterrarium.errors import LLMNotConfiguredError
from kohakuterrarium.llm.base import ToolSchema

from kt_claude_code import provider as provider_mod
from kt_claude_code.errors import ClaudeCodeError
from kt_claude_code.provider import ClaudeCodeProvider
from kt_claude_code.transcript import TURN_KEY, read_turn

from tests.conftest import (
    ScriptedClient,
    ScriptedClients,
    error_reply,
    message,
    result,
    text_events,
    tool_events,
)

WEATHER = ToolSchema("weather", "Weather.", {"type": "object", "properties": {}})
CLOCK = ToolSchema("clock", "Time.", {"type": "object", "properties": {}})
SYSTEM = {"role": "system", "content": "You are Kohaku."}


def _provider(workspace, *scripts, saves=None, **kwargs):
    clients = ScriptedClients(*scripts, saves=saves, workspace=workspace)
    provider = ClaudeCodeProvider(workspace=workspace, client_factory=clients, **kwargs)
    return provider, clients


async def _step(provider, messages, tools=None):
    return "".join([c async for c in provider.chat(messages, tools=tools)])


def _text(text):
    return message(text_events(text)) + [result()]


def _calls(*ids):
    blocks = []
    for index, call_id in enumerate(ids):
        blocks += tool_events(call_id, "weather", {"city": call_id}, index)
    return message(blocks, "tool_use") + [result()]


def _assistant(provider, text=""):
    """The assistant message KT stores after a step."""
    msg = {"role": "assistant", "content": text, **provider.last_assistant_extra_fields}
    if provider.last_tool_calls:
        msg["tool_calls"] = [
            {
                "id": c.id,
                "type": "function",
                "function": {"name": c.name, "arguments": c.arguments},
            }
            for c in provider.last_tool_calls
        ]
    return msg


def _results(provider, value="25C"):
    return [
        {"role": "tool", "tool_call_id": c.id, "content": value}
        for c in provider.last_tool_calls
    ]


def _leftovers(workspace):
    files = (
        list(workspace.project_dir.glob("*")) if workspace.project_dir.exists() else []
    )
    return files + list(workspace.root.glob("system-*"))


async def _settle(provider):
    pool = provider._pool(create=False)
    if pool is not None:
        await pool.wait_closed()


@pytest.fixture(autouse=True)
def no_backoff(monkeypatch):
    monkeypatch.setattr(provider_mod, "backoff_delay", lambda attempt, policy: 0)


class TestReuse:
    async def test_a_tool_loop_and_follow_up_run_on_one_process(self, workspace):
        provider, clients = _provider(
            workspace, _calls("toolu_1"), _text("Sunny."), _text("Bye.")
        )
        convo = [SYSTEM, {"role": "user", "content": "weather?"}]
        assert await _step(provider, convo, [WEATHER]) == ""
        convo += [_assistant(provider), *_results(provider)]
        assert await _step(provider, convo, [WEATHER]) == "Sunny."
        convo += [_assistant(provider, "Sunny."), {"role": "user", "content": "bye"}]
        assert await _step(provider, convo, [WEATHER]) == "Bye."

        [client] = clients.clients
        assert client.options.resume is None
        assert client.startup["system_text"].startswith("You are Kohaku.\n\n")
        prompts = [q["prompt"] for q in clients.queries]
        assert prompts[0] == "weather?"
        [sent] = prompts[1]
        assert sent["message"]["content"] == [
            {"type": "tool_result", "tool_use_id": "toolu_1", "content": "25C"}
        ]
        assert prompts[2] == "bye"
        # Parked, not closed: its files stay until it exits.
        assert not client.disconnected
        assert provider._pool().idle == 1
        await provider.close()
        assert client.disconnected
        assert _leftovers(workspace) == []

    async def test_turns_are_recorded_from_the_live_session_file(self, workspace):
        saves = [_saved("hi", 1, "Hello"), _saved("more", 2, "Again")]
        provider, clients = _provider(
            workspace, _text("Hello"), _text("Again"), saves=saves
        )
        convo = [{"role": "user", "content": "hi"}]
        await _step(provider, convo)
        first = read_turn(provider.last_assistant_extra_fields[TURN_KEY])
        assert [e["uuid"] for e in first["entries"]] == ["u1", "a1", "r1"]
        convo += [_assistant(provider, "Hello"), {"role": "user", "content": "more"}]
        await _step(provider, convo)
        assert len(clients.clients) == 1
        # Only what the process saved during this step belongs to the turn.
        second = read_turn(provider.last_assistant_extra_fields[TURN_KEY])
        assert second["prompt"] == "more"
        assert [e["uuid"] for e in second["entries"]] == ["u2", "a2", "r2"]
        await provider.close()
        assert _leftovers(workspace) == []


class TestFreshProcess:
    @pytest.mark.parametrize("ids", [("c1", "c2"), ("c1", "c2", "c3")])
    async def test_parallel_results_reach_a_process_without_the_cli_answers(
        self, workspace, ids
    ):
        provider, clients = _provider(
            workspace,
            _calls(*ids),
            _text("All sunny."),
            _text("Bye."),
            saves=[_saved_parallel("cities?", ids), [], []],
        )
        convo = [{"role": "user", "content": "cities?"}]
        await _step(provider, convo, [WEATHER])
        assert [c.id for c in provider.last_tool_calls] == list(ids)
        # The process holds the CLI's own answers, so it is not kept.
        assert provider._pool().idle == 0
        convo += [_assistant(provider)]
        convo += [
            {"role": "tool", "tool_call_id": i, "content": f"KT {i}"} for i in ids
        ]
        assert await _step(provider, convo, [WEATHER]) == "All sunny."
        await _settle(provider)
        old, new = clients.clients
        assert old.disconnected and not new.disconnected
        assert clients.queries[1]["prompt"] == "(continue)"
        # Replayed calls, then KT's result for each of them and no other.
        *transcript, unsent = new.startup["transcript"]
        # Without it the CLI puts a reply of its own behind the results.
        assert (unsent["type"], unsent["isApiErrorMessage"]) == ("assistant", True)
        assert [e["uuid"] for e in transcript[:-1]] == ["u1", *(f"r-{i}" for i in ids)]
        assert transcript[-1]["message"]["content"] == [
            {"type": "tool_result", "tool_use_id": i, "content": f"KT {i}"} for i in ids
        ]
        # The new process goes on as usual.
        convo += [
            _assistant(provider, "All sunny."),
            {"role": "user", "content": "bye"},
        ]
        assert await _step(provider, convo, [WEATHER]) == "Bye."
        assert len(clients.clients) == 2
        await provider.close()
        assert _leftovers(workspace) == []

    async def test_a_call_to_a_tool_the_step_lacks_does_not_block_the_next_steps(
        self, workspace
    ):
        saved = _saved_parallel("weather?", ("c1",))
        saved[2]["attachment"]["toolName"] = "mcp__kt__weather"
        provider, clients = _provider(
            workspace, _calls("c1"), _text("Fine."), saves=[saved, []]
        )
        convo = [{"role": "user", "content": "weather?"}]
        await _step(provider, convo, [CLOCK])
        convo += [_assistant(provider), *_results(provider, "Tool not registered")]
        convo += [{"role": "user", "content": "never mind"}]
        assert await _step(provider, convo, [CLOCK]) == "Fine."
        assert len(clients.clients) == 2
        assert clients.queries[1]["prompt"] == "(continue)"
        *transcript, _unsent = clients.clients[1].startup["transcript"]
        assert [e["type"] for e in transcript] == ["user", "assistant", "user"]
        await provider.close()

    async def test_regenerating_starts_a_new_process_and_retires_the_old(
        self, workspace
    ):
        provider, clients = _provider(workspace, _text("One"), _text("Two"))
        convo = [{"role": "user", "content": "hi"}]
        await _step(provider, convo)
        assert await _step(provider, convo) == "Two"
        await _settle(provider)
        old, new = clients.clients
        assert old.disconnected and not new.disconnected
        assert provider._pool().idle == 1
        await provider.close()

    async def test_an_edited_reply_resumes_a_transcript(self, workspace):
        provider, clients = _provider(workspace, _text("Hello"), _text("Fine."))
        convo = [{"role": "user", "content": "hi"}]
        await _step(provider, convo)
        convo += [
            {"role": "assistant", "content": "Edited hello"},
            {"role": "user", "content": "how are you?"},
        ]
        assert await _step(provider, convo) == "Fine."
        assert len(clients.clients) == 2
        second = clients.clients[1]
        assert second.options.resume is not None
        kinds = [e["type"] for e in second.startup["transcript"]]
        assert kinds == ["user", "assistant"]
        await provider.close()
        assert _leftovers(workspace) == []

    @pytest.mark.parametrize("change", ["system", "tools", "model"])
    async def test_a_changed_setup_needs_a_new_process(self, workspace, change):
        provider, clients = _provider(workspace, _calls("toolu_1"), _text("ok"))
        convo = [SYSTEM, {"role": "user", "content": "weather?"}]
        await _step(provider, convo, [WEATHER])
        convo += [_assistant(provider), *_results(provider)]
        tools = [WEATHER]
        step_provider = provider
        if change == "system":
            convo[0] = {"role": "system", "content": "You are someone else."}
        elif change == "tools":
            tools = [WEATHER, CLOCK]
        else:
            step_provider = provider.with_model("opus")
        assert await _step(step_provider, convo, tools) == "ok"
        assert len(clients.clients) == 2
        assert clients.clients[1].options.resume is not None
        await provider.close()
        await step_provider.close()

    async def test_a_dead_parked_process_falls_back_to_a_fresh_one(self, workspace):
        provider, clients = _provider(workspace, _calls("toolu_1"), _text("Sunny."))
        convo = [{"role": "user", "content": "weather?"}]
        await _step(provider, convo, [WEATHER])
        clients.clients[0].disconnected = True
        convo += [_assistant(provider), *_results(provider)]
        assert await _step(provider, convo, [WEATHER]) == "Sunny."
        fresh = clients.clients[1]
        assert fresh.options.resume is not None
        # The deferred call is answered by the fresh process's prompt.
        [sent] = clients.queries[-1]["prompt"]
        assert sent["message"]["content"][0]["tool_use_id"] == "toolu_1"
        await provider.close()

    async def test_a_parked_process_that_exited_quietly_is_replaced(self, workspace):
        provider, clients = _provider(
            workspace, _text("Hello"), ScriptedClient.END, _text("Again")
        )
        convo = [{"role": "user", "content": "hi"}]
        await _step(provider, convo)
        convo += [_assistant(provider, "Hello"), {"role": "user", "content": "more"}]
        assert await _step(provider, convo) == "Again"
        await _settle(provider)
        assert [c.disconnected for c in clients.clients] == [True, False]
        assert clients.clients[1].options.resume is not None
        await provider.close()

    async def test_a_failed_start_leaves_nothing_after_the_end(self, workspace):
        provider, clients = _provider(workspace, retry_policy={"max_retries": 0})
        clients.connect_error = OSError("spawn failed")
        convo = [
            SYSTEM,
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "x"},
            {"role": "user", "content": "go"},
        ]
        with pytest.raises(OSError, match="spawn failed"):
            await _step(provider, convo)
        await _settle(provider)
        assert clients.clients[0].disconnected
        await provider.close()
        assert _leftovers(workspace) == []

    async def test_close_before_any_step_is_a_no_op(self, workspace):
        provider, clients = _provider(workspace)
        await provider.close()
        assert clients.clients == []

    async def test_a_process_that_exits_mid_step_is_an_error(self, workspace):
        provider, clients = _provider(
            workspace, ScriptedClient.END, retry_policy={"max_retries": 0}
        )
        with pytest.raises(RuntimeError, match="before finishing"):
            await _step(provider, [{"role": "user", "content": "hi"}])
        await _settle(provider)
        assert clients.clients[0].disconnected
        assert _leftovers(workspace) == []


class TestClosing:
    async def test_idle_process_exits_after_keep_alive(self, workspace):
        provider, clients = _provider(workspace, _text("Hello"), keep_alive=0.05)
        await _step(provider, [{"role": "user", "content": "hi"}])
        assert not clients.clients[0].disconnected
        await asyncio.sleep(0.15)
        await _settle(provider)
        assert clients.clients[0].disconnected
        assert provider._pool().idle == 0
        assert _leftovers(workspace) == []

    async def test_oldest_idle_process_is_closed_over_the_limit(self, workspace):
        provider, clients = _provider(
            workspace, _text("A"), _text("B"), max_idle_sessions=1
        )
        await _step(provider, [{"role": "user", "content": "first"}])
        await _step(provider.fork(), [{"role": "user", "content": "second"}])
        await _settle(provider)
        assert [c.disconnected for c in clients.clients] == [True, False]
        await _settle(provider)
        await provider._pool().close_all()

    async def test_error_result_closes_the_process_and_retry_starts_fresh(
        self, workspace
    ):
        provider, clients = _provider(
            workspace,
            error_reply("rate_limit", "slow down"),
            _text("ok"),
            retry_policy={"max_retries": 1},
        )
        assert await _step(provider, [{"role": "user", "content": "hi"}]) == "ok"
        await _settle(provider)
        assert [c.disconnected for c in clients.clients] == [True, False]
        await provider.close()

    async def test_a_cli_that_ends_at_once_shows_what_it_wrote(self, workspace):
        provider, clients = _provider(workspace, retry_policy={"max_retries": 0})
        clients.wrote = ["error: unknown option '--thinking'"]
        clients.connect_error = ProcessError("Command failed", exit_code=1)
        with pytest.raises(ClaudeCodeError, match="unknown option") as told:
            await _step(provider, [{"role": "user", "content": "hi"}])
        assert told.value.refusal["kind"] == "program"
        await provider.close()

    async def test_interrupt_closes_the_process_and_cleans_up(self, workspace):
        provider, clients = _provider(
            workspace,
            message(text_events("a", 0) + text_events("b", 1)) + [result()],
        )
        history = [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "x"},
            {"role": "user", "content": "go"},
        ]
        stream = provider.chat(history)
        assert await anext(stream) == "a"
        await stream.aclose()
        await _settle(provider)
        # A process that is still answering does not end with its input.
        assert clients.clients[0].interrupted and clients.clients[0].disconnected
        assert provider._pool().idle == 0
        await provider.close()
        assert _leftovers(workspace) == []

    async def test_no_reuse_after_the_cli_compacted(self, workspace):
        boundary = SystemMessage(
            subtype="compact_boundary",
            data={"compact_metadata": {"trigger": "auto", "pre_tokens": 900_000}},
        )
        provider, clients = _provider(
            workspace, [boundary] + _text("ok"), _text("again")
        )
        convo = [{"role": "user", "content": "hi"}]
        await _step(provider, convo)
        await _settle(provider)
        assert clients.clients[0].disconnected
        convo += [_assistant(provider, "ok"), {"role": "user", "content": "more"}]
        await _step(provider, convo)
        assert len(clients.clients) == 2
        await provider.close()

    async def test_missing_cli_is_a_configuration_error(self, workspace):
        provider, clients = _provider(workspace)
        clients.connect_error = CLINotFoundError("nope")
        with pytest.raises(LLMNotConfiguredError, match="cli_path"):
            await _step(provider, [{"role": "user", "content": "hi"}])
        await _settle(provider)
        assert _leftovers(workspace) == []

    async def test_close_leaves_other_providers_processes_running(self, workspace):
        provider, clients = _provider(workspace, _text("A"), _text("B"))
        other = provider.fork()
        await _step(provider, [{"role": "user", "content": "first"}])
        await _step(other, [{"role": "user", "content": "second"}])
        await provider.close()
        assert [c.disconnected for c in clients.clients] == [True, False]
        await other.close()
        assert clients.clients[1].disconnected

    async def test_keep_alive_zero_uses_one_shot_query(self, workspace):
        calls = []

        async def query_fn(*, prompt, options):
            calls.append(prompt)
            for item in _text("ok"):
                yield item

        clients = ScriptedClients()
        provider = ClaudeCodeProvider(
            workspace=workspace,
            query_fn=query_fn,
            client_factory=clients,
            keep_alive=0,
        )
        assert await _step(provider, [{"role": "user", "content": "hi"}]) == "ok"
        assert calls == ["hi"] and clients.clients == []
        assert provider._pool() is None


def _saved_parallel(prompt, ids):
    """What the CLI saves for parallel calls: it defers the first one and
    answers the others itself."""

    def entry(kind, uid, content):
        return {
            "type": kind,
            "uuid": uid,
            "message": {"role": kind, "content": content},
        }

    calls = [
        {
            "type": "tool_use",
            "id": i,
            "name": "mcp__kt__weather",
            "input": {"city": i},
        }
        for i in ids
    ]
    refusal = "This call did not run. Make it again after that one finishes."
    return [
        entry("user", "u1", prompt),
        *(entry("assistant", f"r-{c['id']}", [c]) for c in calls),
        {
            "type": "attachment",
            "uuid": "d1",
            "attachment": {"type": "hook_deferred_tool", "toolUseID": ids[0]},
        },
        *(
            entry(
                "user",
                f"cli-{i}",
                [
                    {
                        "type": "tool_result",
                        "tool_use_id": i,
                        "content": refusal,
                        "is_error": True,
                    }
                ],
            )
            for i in ids[1:]
        ),
    ]


def _saved(prompt, uid, text):
    return [
        {
            "type": "user",
            "uuid": f"u{uid}",
            "message": {"role": "user", "content": prompt},
        },
        {"type": "attachment", "uuid": f"a{uid}", "attachment": {"type": "date"}},
        {"type": "api-request", "uuid": f"q{uid}"},
        {
            "type": "assistant",
            "uuid": f"r{uid}",
            "message": {
                "role": "assistant",
                "model": "claude-haiku-5-5",
                "content": [{"type": "text", "text": text}],
            },
        },
    ]
