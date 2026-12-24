"""A message with several calls, whose results come at different times and ways."""

import asyncio

import pytest

import kohakuterrarium as kt
from kohakuterrarium.core.agent import Agent
from kohakuterrarium.core.config.types import AgentConfig, InputConfig, OutputConfig
from kohakuterrarium.modules.output.event import UIReply

from kt_claude_code.provider import ClaudeCodeProvider

from tests.cli_stand_in import CliStandIn

RESULTS = {
    "slow": "slow is done",
    "quick": "quick is done",
    "broken": "no such screen",
    "asks": "asks is done",
}


@pytest.mark.parametrize("keep_alive", [300.0, 0.0], ids=["live", "one-shot"])
@pytest.mark.parametrize(
    "together",
    [
        ("slow", "quick"),
        ("asks", "broken"),
        ("quick", "asks", "broken"),
        ("broken", "slow", "asks"),
    ],
    ids="+".join,
)
async def test_each_call_runs_once_and_its_own_result_reaches_the_model(
    tmp_path, workspace, keep_alive, together
):
    ran: list[str] = []
    asked: list[str] = []
    others_done = asyncio.Event()

    def finish(name: str) -> str:
        ran.append(name)
        if set(together) - set(ran) <= {"slow", "asks"}:
            others_done.set()
        return RESULTS[name]

    @kt.tool
    async def slow(screen: str, area: dict) -> str:
        """Ends after the quick ones."""
        await others_done.wait()
        return finish("slow")

    @kt.tool
    async def quick(screen: str, area: dict) -> str:
        """Ends at once."""
        return finish("quick")

    @kt.tool
    async def broken(screen: str, area: dict) -> str:
        """Fails."""
        raise RuntimeError(finish("broken"))

    @kt.tool
    async def asks(screen: str, area: dict) -> str:
        """Runs once the user allowed it."""
        return finish("asks")

    async def the_user_allows_it_later(event, timeout_s=None):
        asked.append(event.id)
        await others_done.wait()
        return UIReply(event.id, "allow_once")

    calls = [f"c{i}-{name}" for i, name in enumerate(together)]
    cli = CliStandIn(calls, ["last-quick"], "All done.")
    config = AgentConfig(
        name="cc",
        system_prompt="Answer briefly.",
        tool_format="native",
        agent_path=tmp_path,
        input=InputConfig(type="none"),
        output=OutputConfig(type="none"),
        tools=[],
        plugins=[{"name": "permgate", "options": {"gated_tools": ["asks"]}}],
    )
    provider = ClaudeCodeProvider(
        workspace=workspace,
        client_factory=cli.client,
        query_fn=cli.query,
        keep_alive=keep_alive,
    )
    agent = await Agent.build(
        config, llm=provider, io="none", tools=[slow, quick, broken, asks]
    )
    agent.output_router.emit_and_wait = the_user_allows_it_later
    await agent.start()
    try:
        turn = await asyncio.wait_for(agent.run("Do it all."), 30)
    finally:
        await agent.stop()

    assert turn.text.strip().endswith("All done.")
    assert sorted(ran) == sorted([*together, "quick"])
    assert len(asked) == together.count("asks")
    # What the model read last: every call once, with KT's result and no other.
    results: dict[str, list[str]] = {}
    for _, content in cli.sent:
        for block in content if isinstance(content, list) else []:
            if block["type"] == "tool_result":
                results.setdefault(block["tool_use_id"], []).append(str(block))
    names = {**dict(zip(calls, together)), "last-quick": "quick"}
    assert results.keys() == names.keys()
    for call, name in names.items():
        [result] = results[call]
        assert RESULTS[name] in result
