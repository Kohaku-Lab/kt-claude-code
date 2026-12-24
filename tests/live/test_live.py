"""Contract tests against the real, signed-in Claude Code CLI.

Opt in with ``KT_CLAUDE_LIVE=1``. They spend a little of the user's own plan
usage (haiku, a few short steps) and are the alarm for CLI format changes.
"""

import base64
import importlib.util
import os
import re
import struct
import zlib

import pytest
from claude_agent_sdk import ClaudeSDKClient

import kohakuterrarium as kt
from kohakuterrarium.core.agent import Agent
from kohakuterrarium.core.config.types import AgentConfig, InputConfig, OutputConfig
from kohakuterrarium.errors import LLMNotConfiguredError
from kohakuterrarium.llm.base import ToolSchema

from kt_claude_code.catalog import FAMILIES
from kt_claude_code.discovery import ModelListCache, ModelListError, list_models
from kt_claude_code.provider import ClaudeCodeProvider
from kt_claude_code.workspace import Workspace

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(
        os.environ.get("KT_CLAUDE_LIVE") != "1", reason="set KT_CLAUDE_LIVE=1"
    ),
]

MODEL = os.environ.get("KT_CLAUDE_LIVE_MODEL", "haiku")
CITY = {
    "type": "object",
    "properties": {"city": {"type": "string"}},
    "required": ["city"],
}
WEATHER = ToolSchema("weather", "Current weather for a city.", CITY)
LOCAL_TIME = ToolSchema("local_time", "Current local time for a city.", CITY)
AIR = ToolSchema("air_quality", "Current air quality index for a city.", CITY)


def _png(rgb: tuple[int, int, int]) -> str:
    raw = b"".join(b"\x00" + bytes(rgb) * 16 for _ in range(16))

    def chunk(tag: bytes, data: bytes) -> bytes:
        body = tag + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))

    header = struct.pack(">IIBBBBB", 16, 16, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
    png += chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(png).decode()


@pytest.fixture
def workspace(tmp_path):
    """A throwaway workspace whose (empty) CLI project folder is removed after."""
    ws = Workspace(tmp_path / "ws")
    yield ws
    if ws.project_dir.is_dir():
        ws.project_dir.rmdir()


class CountingClients:
    """Wraps ``ClaudeSDKClient`` to count the CLI processes a provider starts."""

    def __init__(self):
        self.started = 0

    def __call__(self, options):
        self.started += 1
        return ClaudeSDKClient(options)


@pytest.fixture
def clients():
    return CountingClients()


@pytest.fixture
async def provider(workspace, clients):
    llm = ClaudeCodeProvider(model=MODEL, workspace=workspace, client_factory=clients)
    yield llm
    await llm.close()


async def _step(provider, messages, tools=None) -> str:
    return "".join([c async for c in provider.chat(messages, tools=tools)])


def _leftovers(provider) -> list:
    project = provider._workspace.project_dir
    files = list(project.glob("*.jsonl")) if project.exists() else []
    return files + list(provider._workspace.root.glob("system-*.md"))


async def test_plain_step_uses_kt_system_prompt_and_cleans_up(provider):
    text = await _step(
        provider,
        [
            {"role": "system", "content": "Reply with exactly: PONG-<n>."},
            {"role": "user", "content": "7"},
        ],
    )
    assert "PONG-7" in text
    assert provider.last_tool_calls == []
    assert provider.last_usage.get("completion_tokens", 0) > 0
    await provider.close()
    assert _leftovers(provider) == []


@pytest.mark.parametrize("keep_alive", [300.0, 0.0], ids=["live", "one-shot"])
@pytest.mark.parametrize("count", [2, 3])
async def test_native_tool_round_trip_with_parallel_calls(
    workspace, clients, keep_alive, count
):
    provider = ClaudeCodeProvider(
        model=MODEL, workspace=workspace, keep_alive=keep_alive, client_factory=clients
    )
    question = "Weather in Taipei and local time in Tokyo?"
    answers = {"weather": "29C, code word ZEBRA", "local_time": "21:05"}
    if count == 3:
        question = "Weather in Taipei, local time in Tokyo and air quality in Osaka?"
        answers["air_quality"] = "AQI 57"
    tools = [WEATHER, LOCAL_TIME, AIR][:count]
    messages = [
        {"role": "system", "content": "Use tools; call independent tools together."},
        {"role": "user", "content": question},
    ]
    await _step(provider, messages, tools=tools)
    calls = provider.last_tool_calls
    assert sorted(c.name for c in calls) == sorted(answers)
    messages.append(
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": c.id,
                    "type": "function",
                    "function": {"name": c.name, "arguments": c.arguments},
                }
                for c in calls
            ],
            **provider.last_assistant_extra_fields,
        }
    )
    for c in calls:
        messages.append(
            {"role": "tool", "tool_call_id": c.id, "content": answers[c.name]}
        )
    text = await _step(provider, messages, tools=tools)
    # Every result reached the model, so it asks for none of them again.
    assert provider.last_tool_calls == []
    assert "29" in text and "21:05" in text
    assert count == 2 or "57" in text
    # The process that asked for the calls cannot take their results.
    assert clients.started == (2 if keep_alive else 0)
    await provider.close()
    assert _leftovers(provider) == []


async def test_foreign_tool_ids_and_image_results(provider):
    messages = [
        {"role": "user", "content": "Fetch the swatch image, then name its colour."},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "job_7:abc",
                    "type": "function",
                    "function": {"name": "weather", "arguments": '{"city": "x"}'},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "job_7:abc",
            "content": [
                {"type": "image_url", "image_url": {"url": _png((0, 0, 255))}},
            ],
        },
    ]
    text = await _step(provider, messages, tools=[WEATHER])
    assert "blue" in text.lower()


@pytest.mark.parametrize("together", [1, 2])
async def test_screenshots_cost_one_file_and_keep_the_cache(
    workspace, clients, together
):
    """15 pictures, one or two per step: all are seen, and nothing is resent."""
    provider = ClaudeCodeProvider(
        model=MODEL, workspace=workspace, client_factory=clients
    )
    colours = {"red": (255, 0, 0), "green": (0, 160, 0), "blue": (0, 0, 255)}
    names = [list(colours)[i % 3] for i in range(15)]
    messages = [
        {"role": "system", "content": "You look at swatches with the weather tool."},
        {
            "role": "user",
            "content": f"Call weather {together} at a time for city 1, 2 and so on up "
            "to 15; each answer is a colour swatch. Then list the 15 colours in "
            "order, one word each.",
        },
    ]
    files, usages, shown = set(), [], 0
    for _ in range(20):
        text = await _step(provider, messages, tools=[WEATHER])
        usages.append(dict(provider.last_usage))
        files |= {p.name for p in workspace.project_dir.glob("*.jsonl")}
        calls = provider.last_tool_calls
        messages.append(
            {
                "role": "assistant",
                "content": text,
                "tool_calls": [
                    {
                        "id": c.id,
                        "type": "function",
                        "function": {"name": c.name, "arguments": c.arguments},
                    }
                    for c in calls
                ],
                **provider.last_assistant_extra_fields,
            }
        )
        if not calls:
            break
        for c in calls:
            swatch = _png(colours[names[shown % 15]])
            shown += 1
            content = [{"type": "image_url", "image_url": {"url": swatch}}]
            messages.append({"role": "tool", "tool_call_id": c.id, "content": content})
    said = [w for w in re.findall(r"[a-z]+", text.lower()) if w in colours]
    assert said[-15:] == names
    assert len(files) == 1
    if together == 1:
        assert clients.started == 1
    for usage in usages[2:]:
        assert usage.get("cached_tokens", 0) >= 0.7 * usage["prompt_tokens"], usages
    await provider.close()
    assert _leftovers(provider) == []


async def test_kt_agent_runs_its_own_tool(tmp_path, workspace):
    seen: list[str] = []

    @kt.tool
    def secret_code(city: str) -> str:
        """Return the secret code for a city."""
        seen.append(city)
        return f"code for {city} is KOHAKU-42"

    config = AgentConfig(
        name="cc-live",
        system_prompt="Answer briefly. Use tools when asked.",
        tool_format="native",
        agent_path=tmp_path,
        input=InputConfig(type="none"),
        output=OutputConfig(type="none"),
        tools=[],
    )
    agent = await Agent.build(
        config,
        llm=ClaudeCodeProvider(model=MODEL, workspace=workspace),
        io="none",
        tools=[secret_code],
    )
    await agent.start()
    try:
        result = await agent.run("Get the secret code for Kyoto and tell me it.")
    finally:
        await agent.stop()
    assert seen == ["Kyoto"]
    assert "KOHAKU-42" in result.text


async def test_not_signed_in_is_a_typed_error(tmp_path, monkeypatch):
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "empty-config"))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    provider = ClaudeCodeProvider(model=MODEL, workspace=Workspace(tmp_path / "ws"))
    with pytest.raises(LLMNotConfiguredError, match="auth login"):
        await _step(provider, [{"role": "user", "content": "hi"}])


@pytest.mark.skipif(
    importlib.util.find_spec("kohakuterrarium.llm.discovery") is None,
    reason="KohakuTerrarium without model discovery",
)
async def test_model_list_from_the_handshake(isolated_homes):
    models = await ClaudeCodeProvider.discover_models(None)
    ids = [m.id for m in models]
    # Aliases first, then exact ids; each takes the effort levels it reports.
    assert set(ids[:2]) <= set(FAMILIES) and {"opus", "sonnet", "haiku"} <= set(ids)
    assert any(i.startswith("claude-") for i in ids)
    assert all(m.name and m.reasoning_levels for m in models)
    assert all(m.max_context == 1_000_000 for m in models)
    # The handshake ran in the provider's own working directory.
    workspace = isolated_homes / "kt" / "claude-code" / "workspace"
    assert workspace.is_dir()


@pytest.mark.skipif(
    importlib.util.find_spec("kohakuterrarium.llm.discovery") is None,
    reason="KohakuTerrarium without model discovery",
)
async def test_model_list_when_signed_out_is_a_clear_error(tmp_path, monkeypatch):
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "empty-config"))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    with pytest.raises(ModelListError, match="auth login"):
        await list_models(str(tmp_path), ModelListCache())


def test_doctor_reports_sign_in():
    assert "signed in via" in ClaudeCodeProvider.doctor()


@pytest.mark.parametrize("keep_alive", [300.0, 0.0], ids=["live", "one-shot"])
async def test_prompt_cache_holds_across_steps(tmp_path, workspace, keep_alive):
    clients = CountingClients()
    llm = ClaudeCodeProvider(
        model=MODEL, workspace=workspace, keep_alive=keep_alive, client_factory=clients
    )
    usages: list[dict] = []
    parallel_steps = 0
    step = llm._one_step

    async def record(messages, tools):
        nonlocal parallel_steps
        async for chunk in step(messages, tools):
            yield chunk
        usages.append(dict(llm.last_usage))
        parallel_steps += len(llm.last_tool_calls) > 1

    llm._one_step = record

    @kt.tool
    def secret_code(city: str) -> str:
        """Return the secret code for a city."""
        return f"code for {city} is KOHAKU-{len(city)}"

    config = AgentConfig(
        name="cc-cache",
        system_prompt="Answer briefly. Use tools when asked. " + "Context. " * 1200,
        tool_format="native",
        agent_path=tmp_path,
        input=InputConfig(type="none"),
        output=OutputConfig(type="none"),
        tools=[],
    )
    agent = await Agent.build(config, llm=llm, io="none", tools=[secret_code])
    await agent.start()
    try:
        await agent.run("Get the secret code for Kyoto.")
        await agent.run("And for Osaka and Nara? Call the tool for both at once.")
        await agent.run("Which code was shortest?")
    finally:
        await agent.stop()
    assert len(usages) >= 5
    # One process for the whole conversation, plus one after each step with
    # parallel calls; or one per step without keep-alive.
    assert clients.started == (1 + parallel_steps if keep_alive else 0)
    assert _leftovers(llm) == []
    # Every step after the first re-reads almost all of its prompt; without
    # the recorded-turn replay each step re-wrote the whole context.
    for usage in usages[1:]:
        assert usage.get("cached_tokens", 0) >= 0.9 * usage["prompt_tokens"], usages
