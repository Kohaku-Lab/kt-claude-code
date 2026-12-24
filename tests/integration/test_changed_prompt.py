"""KT changes the system prompt or the tools while a conversation goes on.

The model must know the current ones, and what the prompt cache holds must stay
as it was until the conversation begins anew. The CLI is a stand-in that, like
the real one, prefers the system prompt it saved to the one it is given.
"""

import json

import pytest

from kohakuterrarium import Agent
from kohakuterrarium.core.config.types import AgentConfig
from kohakuterrarium.llm.base import ToolSchema

from kt_claude_code import beginning
from kt_claude_code.options import FOLDER_NOTE
from kt_claude_code.provider import ClaudeCodeProvider

from tests.cli_stand_in import CliStandIn

LOOK = ToolSchema("look", "A screenshot.", {"type": "object", "properties": {}})
DRAW = ToolSchema("draw", "A drawing.", {"type": "object", "properties": {}})
STAYS = "You are Moss.\n\n## Library\nOpen every day. " + "Be friendly. " * 200
CODE = "\n\n## Code\nThe code is "
TEAM = "\n\n## Team\nYour channel is `chat`."


class Talk:
    """A conversation that KT saves and reads again between any two steps."""

    def __init__(self, workspace, keep_alive):
        self.cli = CliStandIn(*(f"answer {i}" for i in range(20)))
        self.workspace, self.keep_alive = workspace, keep_alive
        self.history: list[dict] = []
        self.model = "sonnet"
        self.restart()

    def restart(self):
        self.provider = ClaudeCodeProvider(
            self.model,
            workspace=self.workspace,
            client_factory=self.cli.client,
            query_fn=self.cli.query,
            keep_alive=self.keep_alive,
        )

    async def say(self, text, system, tools=(LOOK, DRAW)):
        """One step; returns the system prompt and the messages it sent.

        Every prompt ends with the word on Claude Code's own folder.
        """
        self.history.append({"role": "user", "content": text})
        messages = [{"role": "system", "content": system}, *self.history]
        chunks = [c async for c in self.provider.chat(messages, tools=list(tools))]
        fields = json.loads(
            json.dumps(self.provider.last_assistant_extra_fields, sort_keys=True)
        )
        self.history.append({"role": "assistant", "content": "".join(chunks), **fields})
        system, note = self.cli.system.rsplit("\n\n", 1)
        assert note == FOLDER_NOTE
        return system, [text for _, text in self.cli.request]


@pytest.fixture
def older_kt(monkeypatch):
    """A KohakuTerrarium that changes its system message whenever something changes."""
    monkeypatch.setattr(beginning, "KT_KEEPS_PROMPT", False)


def _notes(sent):
    return [text for text in sent if text.startswith("<system-reminder>")]


@pytest.mark.usefixtures("older_kt")
@pytest.mark.parametrize("restarts", [False, True])
@pytest.mark.parametrize("keep_alive", [300, 0])
async def test_a_change_is_told_once_and_the_beginning_stays(
    workspace, keep_alive, restarts
):
    talk = Talk(workspace, keep_alive)
    first = STAYS + CODE + "7315"

    async def say(text, system, **kwargs):
        if restarts:
            await talk.provider.close()
            talk.restart()
        return await talk.say(text, system, **kwargs)

    assert await say("one", first) == (first, ["one"])
    system, before = await say("two", first)
    assert (system, before) == (first, ["one", "answer 0", "two"])

    # A changed section, and only that one, comes with the next message.
    system, sent = await say("three", STAYS + CODE + "8842")
    note = sent[-2]
    assert system == first
    assert sent == [*before, "answer 1", note, "three"]
    assert "The code is 8842" in note and "Library" not in note
    assert "7315" not in note

    # Once told, it is not told again.
    before = sent
    system, sent = await say("four", STAYS + CODE + "8842")
    assert (system, sent) == (first, [*before, "answer 2", "four"])

    # The creature joins a team, a section ends and a tool is switched off.
    before = sent
    system, sent = await say("five", STAYS + TEAM, tools=[LOOK])
    note = sent[-2]
    assert (system, sent) == (first, [*before, "answer 3", note, "five"])
    assert "Your channel is `chat`" in note and "8842" not in note
    assert "no longer apply: Code" in note
    assert "do not call them: draw" in note and "look" not in note
    await talk.provider.close()


@pytest.mark.usefixtures("older_kt")
@pytest.mark.parametrize("keep_alive", [300, 0])
@pytest.mark.parametrize("why", ["compacted", "new tool", "model", "replaced"])
async def test_a_new_beginning_has_the_current_prompt_and_nothing_old(
    workspace, keep_alive, why
):
    talk = Talk(workspace, keep_alive)
    now, tools = STAYS + CODE + "8842", [LOOK]
    await talk.say("one", STAYS + CODE + "7315", tools)
    _, sent = await talk.say("two", now, tools)
    assert len(_notes(sent)) == 1
    expected = ["one", "answer 0", "two", "answer 1", "three"]
    if why == "compacted":
        talk.history[:2] = [{"role": "user", "content": "Summary."}]
        expected = ["Summary.", *expected[2:]]
    elif why == "new tool":
        tools = [LOOK, DRAW]
    elif why == "replaced":
        # KT may put a section back that the former prompt had too.
        now = "You are Fern." + CODE + "8842"
    else:
        await talk.provider.close()
        talk.model = "opus"
        talk.restart()
    assert await talk.say("three", now, tools) == (now, expected)
    # It goes on from there like any other conversation.
    system, sent = await talk.say("four", now + TEAM, tools)
    assert system == now
    [note] = _notes(sent)
    assert sent == [*expected, "answer 2", note, "four"]
    await talk.provider.close()


@pytest.mark.usefixtures("older_kt")
async def test_what_kt_has_told_itself_is_not_told_again(workspace):
    talk = Talk(workspace, 300)
    await talk.say("one", STAYS)
    told = f"Your instructions changed:{TEAM}\n\ntwo"
    _, sent = await talk.say(told, STAYS)
    _, sent = await talk.say("three", STAYS + TEAM)
    assert sent == ["one", "answer 0", told, "answer 1", "three"]
    await talk.provider.close()


@pytest.mark.parametrize("keep_alive", [300, 0])
async def test_a_prompt_that_kt_builds_anew_takes_the_place_of_the_former(
    workspace, keep_alive, monkeypatch
):
    # Told in a user message, the model goes by the former prompt where they differ.
    monkeypatch.setattr(beginning, "KT_KEEPS_PROMPT", True)
    talk = Talk(workspace, keep_alive)
    await talk.say("one", STAYS + CODE + "7315")
    now = STAYS + CODE + "8842"
    expected = ["one", "answer 0", "two"]
    assert await talk.say("two", now) == (now, expected)
    expected += ["answer 1", "three"]
    assert await talk.say("three", now) == (now, expected)
    await talk.provider.close()


async def test_a_creature_hears_a_change_once_whichever_kt_tells_it(workspace):
    cli = CliStandIn(*(f"answer {i}" for i in range(9)))
    provider = ClaudeCodeProvider(
        "sonnet", workspace=workspace, client_factory=cli.client, query_fn=cli.query
    )
    config = AgentConfig(name="moss", system_prompt="You are Moss.")
    agent = await Agent.build(config, llm=provider, io="headless")
    await agent.start()
    try:
        await agent.run("one")
        first = cli.system
        agent.set_system_prompt_section("desk", "## Desk\nThe desk is on floor 3.")
        await agent.run("two")
        await agent.run("three")
        assert cli.system == first and "Desk" not in first
        told = "\n".join(text for _, text in cli.request)
        assert told.count("The desk is on floor 3.") == 1
    finally:
        await agent.stop()
        await provider.close()


@pytest.mark.parametrize("keep_alive", [300, 0])
async def test_what_a_plugin_adds_to_one_request_reaches_the_model(
    workspace, keep_alive
):
    cli = CliStandIn("answer 0", ["c1"], "answer 2", "answer 3")
    provider = ClaudeCodeProvider(
        "sonnet",
        workspace=workspace,
        client_factory=cli.client,
        query_fn=cli.query,
        keep_alive=keep_alive,
    )
    history = [{"role": "system", "content": STAYS}]

    async def step(added, *new):
        """KT saves ``new`` and the answer, but not what a plugin ``added``."""
        history.extend(new)
        request = [*history, {"role": "user", "content": added}]
        text = "".join([c async for c in provider.chat(request, tools=[LOOK])])
        answer = {"role": "assistant", "content": text}
        if calls := provider.last_tool_calls:
            answer["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {"name": call.name, "arguments": call.arguments},
                }
                for call in calls
            ]
        history.append(answer | provider.last_assistant_extra_fields)
        assert cli.system == f"{STAYS}\n\n{FOLDER_NOTE}"
        return "\n".join(part for said in cli.request[-3:] for part in said[1:])

    assert "clock 1" in await step("clock 1", {"role": "user", "content": "one"})
    sent = await step("clock 2", {"role": "user", "content": "two"})
    assert "two" in sent and "clock 2" in sent
    result = {"role": "tool", "tool_call_id": "c1", "content": "a meadow"}
    sent = await step("clock 3", result)
    assert "a meadow" in sent and "clock 3" in sent
    sent = await step("clock 4", {"role": "user", "content": "four"})
    assert "four" in sent and "clock 4" in sent
    await provider.close()
