"""A conversation with pictures that KT saves, and goes on with another day."""

import base64
import io
import json
import random

import pytest
from PIL import Image

import kohakuterrarium as kt
from kohakuterrarium import Terrarium
from kohakuterrarium.core.config.types import AgentConfig, InputConfig, OutputConfig
from kohakuterrarium.llm.message import ImagePart, TextPart
from kohakuterrarium.modules.tool.base import ToolResult

from kt_claude_code.provider import ClaudeCodeProvider

from tests.cli_stand_in import CliStandIn


def _picture(seed: int) -> str:
    noise = random.Random(seed).randbytes(80 * 60 * 3)
    buffer = io.BytesIO()
    Image.frombytes("RGB", (80, 60), noise).save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _part(data: str) -> ImagePart:
    return ImagePart(url=f"data:image/png;base64,{data}")


def _holds(saved: bytes, picture: str) -> bool:
    """Whether any piece of ``picture`` is in ``saved``, which is cut in pages."""
    pieces = range(0, len(picture) - 100, 1000)
    return any(picture[i + 60 : i + 160].encode("ascii") in saved for i in pieces)


def _provider(workspace, cli: CliStandIn) -> ClaudeCodeProvider:
    return ClaudeCodeProvider(
        workspace=workspace, client_factory=cli.client, query_fn=cli.query
    )


def _as_0_4_3(prompt, entries, **_later):
    """The turn as versions up to 0.4.3 recorded it."""
    kinds = ("user", "assistant", "attachment")
    return {"prompt": prompt, "entries": [e for e in entries if e["type"] in kinds]}


@pytest.mark.parametrize("version", ["0.4.3", "now"])
async def test_a_saved_conversation_resumes_with_the_same_request(
    workspace, tmp_path, monkeypatch, version
):
    shots = [_picture(i) for i in range(6)]
    taken = iter(shots)

    @kt.tool
    def look(screen: str, area: dict):
        """Take a screenshot."""
        return ToolResult(output=[_part(next(taken))])

    config = AgentConfig(
        name="cc",
        system_prompt="Answer briefly.",
        tool_format="native",
        agent_path=tmp_path,
        input=InputConfig(type="none"),
        output=OutputConfig(type="none"),
        tools=[],
    )
    first = CliStandIn(["a"], ["b"], ["c", "d"], ["e"], "All seen.", "Same.", "Yes.")
    engine = Terrarium(session_dir=str(tmp_path / "sessions"))
    creature = await engine.add_creature(
        config, llm=_provider(workspace, first), tools=[look]
    )
    with monkeypatch.context() as patch:
        if version == "0.4.3":
            patch.setattr("kt_claude_code.provider.record_turn", _as_0_4_3)
        await creature.agent.run("Look around.")
        await creature.agent.run([TextPart(text="And this one?"), _part(shots[5])])
        await creature.agent.run("Is it like this? " + "A long description. " * 200)
    await engine.shutdown()

    files = [p for p in (tmp_path / "sessions").iterdir() if p.is_file()]
    saved = b"".join(p.read_bytes() for p in files)
    carried = [_holds(saved, shot) for shot in shots[:5]]
    # KT keeps the pictures of tools as files of their own. Old turns carried
    # them as well, except those of parallel calls, which no prompt brings.
    old = version == "0.4.3"
    assert carried == [old, old, False, False, old]

    then = CliStandIn("Later.")
    [session] = [p for p in files if p.name.endswith(".kohakutr")]
    engine = await Terrarium.resume(str(session), llm=_provider(workspace, then))
    [creature] = engine.list_creatures()
    await creature.agent.run("Go on.")
    await engine.shutdown()
    before, now = first.sent, then.sent[: len(first.sent)]
    assert before == now
    # Either of the two parallel calls may have taken its picture first.
    swapped = [*shots[:2], shots[3], shots[2], *shots[4:]]
    pictures = [said[1] for said in then.request if said[0] == "picture"]
    assert pictures in (shots, swapped)
    if version == "now":
        # The prompt cache applies only to the same bytes, order of keys included.
        assert json.dumps(before) == json.dumps(now)
