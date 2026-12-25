"""The package as a KohakuTerrarium user meets it: install, pick a preset, chat.

Only the SDK client is scripted; KT's installer, profile resolution, agent
loop, tool execution, model switching, doctor and uninstall all run for real.
"""

import asyncio
import dataclasses
import importlib.util
import time
from pathlib import Path

import pytest
import yaml

import kohakuterrarium as kt
from kohakuterrarium.cli.doctor import doctor_cli
from kohakuterrarium.core.agent import Agent
from kohakuterrarium.core.config.types import AgentConfig, InputConfig, OutputConfig
from kohakuterrarium.llm.profiles.backends import load_backends, load_yaml_store
from kohakuterrarium.llm.profiles.resolve import resolve_controller_llm
from kohakuterrarium.packages.install import install_package, uninstall_package
from kohakuterrarium.studio.identity.api_keys import list_keys_payload

from kt_claude_code import catalog
from kt_claude_code import provider as provider_mod
from kt_claude_code.options import KT_WAITS

from tests.conftest import (
    HANDSHAKE_MODELS,
    HandshakeClients,
    ScriptedClients,
    error_reply,
    message,
    rate_limited,
    result,
    text_events,
    tool_events,
)

PACKAGE_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.skipif(not KT_WAITS, reason="this KT does not wait for a service")
async def test_without_a_network_kt_waits_and_the_turn_goes_on(tmp_path, workspace):
    fake = ScriptedClients(
        error_reply("server_error", "API Error: Connection refused (ECONNREFUSED)"),
        message(text_events("Back again.")) + [result()],
    )
    provider = provider_mod.ClaudeCodeProvider(
        "haiku",
        workspace=workspace,
        client_factory=fake,
        retry_policy={"max_retries": 0},
    )
    config = AgentConfig(
        name="cc",
        system_prompt="Answer briefly.",
        tool_format="native",
        agent_path=tmp_path,
        input=InputConfig(type="none"),
        output=OutputConfig(type="none"),
        tools=[],
        outage={"first_wait": 0.01},
    )
    agent = await Agent.build(config, llm=provider, io="none")
    await agent.start()
    try:
        turn = await agent.run("Are you there?")
        assert turn.text.strip() == "Back again."
        assert len(fake.clients) == 2
    finally:
        await agent.stop()


@pytest.mark.skipif(not KT_WAITS, reason="KohakuTerrarium that does not wait itself")
async def test_a_used_up_limit_is_waited_for_until_it_comes_back(workspace):
    fake = ScriptedClients(
        rate_limited("You've hit your 5-hour limit", resets_at=time.time() + 0.5),
        message(text_events("Back again.")) + [result()],
    )
    provider = provider_mod.ClaudeCodeProvider(
        "haiku", workspace=workspace, client_factory=fake
    )
    # Only the time that the service told ends this wait.
    config = AgentConfig(
        name="patient", system_prompt="Go on.", tools=[], outage={"first_wait": 3600}
    )
    agent = await Agent.build(config, llm=provider, io="none")
    await agent.start()
    try:
        turn = await asyncio.wait_for(agent.run("Are you there?"), 20)
        assert turn.text.strip() == "Back again."
        assert len(fake.clients) == 2
    finally:
        await agent.stop()


async def test_install_select_chat_with_tools_switch_and_uninstall(
    tmp_path, monkeypatch, capsys
):
    assert (
        install_package(str(PACKAGE_ROOT), editable=True, deps="never")
        == "kt-claude-code"
    )

    # The backend type and its presets come from the installed manifest.
    assert load_backends()["claude-code"].backend_type == "claude-code"
    profile = resolve_controller_llm({}, llm="claude-code/claude-code-haiku")
    assert (profile.backend_type, profile.model) == ("claude-code", "haiku")
    assert (profile.max_context, profile.reasoning_effort) == (1_000_000, "high")
    # Every shipped preset resolves through KT to this backend.
    for preset in yaml.safe_load((PACKAGE_ROOT / "kohaku.yaml").read_text())[
        "llm_presets"
    ]:
        resolved = resolve_controller_llm({}, llm=f"claude-code/{preset['name']}")
        assert resolved.backend_type == "claude-code"
        assert resolved.model == preset["model"]
    # KT never offers an API-key slot for it.
    assert "claude-code" not in {row["provider"] for row in list_keys_payload()}

    await _check_model_discovery(monkeypatch)

    fake = ScriptedClients(
        message(tool_events("toolu_1", "secret_code", {"city": "Kyoto"}, 0), "tool_use")
        + [result()],
        message(text_events("The code is KOHAKU-42.")) + [result()],
        message(text_events("Same process.")) + [result()],
        message(text_events("Still here.")) + [result()],
        message(text_events("Deep.")) + [result()],
    )
    monkeypatch.setattr(provider_mod, "ClaudeSDKClient", fake)

    seen: list[str] = []

    @kt.tool
    def secret_code(city: str) -> str:
        """Return the secret code for a city."""
        seen.append(city)
        return f"code for {city} is KOHAKU-42"

    config = AgentConfig(
        name="cc",
        system_prompt="Answer briefly.",
        tool_format="native",
        agent_path=tmp_path,
        input=InputConfig(type="none"),
        output=OutputConfig(type="none"),
        tools=[],
    )
    agent = await Agent.build(
        config, llm="claude-code/claude-code-haiku", io="none", tools=[secret_code]
    )
    await agent.start()
    try:
        assert type(agent.llm).__name__ == "ClaudeCodeProvider"
        first = await agent.run("Secret code for Kyoto?")
        # KT ran its own tool; the CLI only proposed the call.
        assert seen == ["Kyoto"]
        assert "KOHAKU-42" in first.text
        # The tool step and the answer ran on one CLI process: KT's history
        # continued exactly what that process holds.
        [process] = fake.clients
        assert set(process.options.mcp_servers) == {"kt"}
        assert "Answer briefly." in process.startup["system_text"]
        assert process.options.model == "haiku"
        sent = fake.queries[1]["prompt"]
        results = [
            b for b in sent[0]["message"]["content"] if b["type"] == "tool_result"
        ]
        assert [r["content"] for r in results] == ["code for Kyoto is KOHAKU-42"]

        # The next user turn on the same model reuses it too.
        assert (await agent.run("Same one?")).text.strip() == "Same process."
        assert len(fake.clients) == 1
        assert fake.queries[2] == {"client": 0, "prompt": "Same one?"}

        assert agent.switch_model("claude-code/claude-code-sonnet") == (
            "claude-code/claude-code-sonnet"
        )
        second = await agent.run("Are you there?")
        assert second.text.strip() == "Still here."
        # Another model needs another process, started on resumed history.
        sonnet = fake.clients[1]
        assert sonnet.options.model == "sonnet"
        assert len(sonnet.startup["transcript"]) >= 3
        # The default effort comes from the preset.
        assert sonnet.options.effort == "high"

        # A pinned version with variations: effort reaches the CLI, the
        # context option sets where KT compacts.
        selector = "claude-code/claude-code-opus-5.5@reasoning=max,context=200k"
        agent.switch_model(selector)
        assert (await agent.run("Think hard.")).text.strip() == "Deep."
        assert fake.clients[2].options.model == "claude-opus-5-5"
        assert fake.clients[2].options.effort == "max"
        varied = resolve_controller_llm({}, llm=selector)
        assert (varied.max_context, varied.reasoning_effort) == (200_000, "max")
    finally:
        await agent.stop()
    # Stopping the agent stops every CLI process it left running.
    assert [c.disconnected for c in fake.clients] == [True, True, True]

    # Nothing package-provided leaked into the user's provider file.
    assert "claude-code" not in (load_yaml_store().get("backends") or {})

    monkeypatch.setattr(provider_mod, "login_status", lambda: "signed in via test")
    monkeypatch.setenv("LC_ALL", "en_US.UTF-8")
    # As a command it has no running loop of its own around it.
    done = await asyncio.to_thread(doctor_cli, llm="claude-code/claude-code-haiku")
    assert done == 0
    assert "backend status (claude-code)" in capsys.readouterr().out

    assert uninstall_package("kt-claude-code") is True
    assert "claude-code" not in load_backends()
    with pytest.raises(
        ValueError, match="No LLM model configured|Model profile not found"
    ):
        await Agent.build(config, llm="claude-code/claude-code-haiku", io="none")


async def _check_model_discovery(monkeypatch):
    """KT's provider-models list reads the CLI handshake (KohakuTerrarium 2.2.3+)."""
    if importlib.util.find_spec("kohakuterrarium.llm.discovery") is None:
        return
    from kohakuterrarium.llm import discovery

    newer = {
        "value": "claude-opus-5-9",
        "resolvedModel": "claude-opus-5-9",
        "displayName": "Opus 5.9",
        "supportedEffortLevels": ["low", "medium", "high", "max"],
    }
    handshake = HandshakeClients(models=[*HANDSHAKE_MODELS, newer])
    monkeypatch.setattr(catalog, "ClaudeSDKClient", handshake)
    models = await discovery.discover_models("claude-code")
    ids = [m.id for m in models]
    assert ids[:5] == ["opus", "fable", "sonnet", "haiku", "claude-opus-5-9"]
    assert {"claude-opus-5-5", "claude-fable-5-2"} <= set(ids)
    assert all(m.max_context == 1_000_000 and m.reasoning_levels for m in models)
    # One handshake, cached for the next request.
    await discovery.discover_models("claude-code")
    assert len(handshake.options) == 1

    if "preset" not in {f.name for f in dataclasses.fields(discovery.DiscoveredModel)}:
        return
    drafts = {d["model"]: d for d in discovery.suggested_presets("claude-code", models)}
    # A model with a shipped preset mirrors it.
    assert drafts["opus"]["name"] == "claude-code-opus"
    assert drafts["opus"]["reasoning_effort"] == "high"
    assert set(drafts["opus"]["variation_groups"]["reasoning"]) == {
        "low",
        "medium",
        "high",
        "xhigh",
        "max",
    }
    # A model without one takes the package's suggestion over the sibling's.
    new = drafts["claude-opus-5-9"]
    assert new["reasoning_effort"] == "high"
    assert new["context_window"] == 1_000_000
    assert new["variation_groups"] == {
        "reasoning": {
            e: {"reasoning_effort": e} for e in ("low", "medium", "high", "max")
        }
    }
