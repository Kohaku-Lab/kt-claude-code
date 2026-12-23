"""A conversation with many pictures: what is sent, what is written, what stays.

The CLI is a stand-in that keeps its session file as the real one does.
"""

import asyncio
import base64
import io
import os
import time

import pytest
from PIL import Image

from kohakuterrarium.llm.base import ToolSchema

from kt_claude_code.provider import ClaudeCodeProvider

from tests.cli_stand_in import CliStandIn

LOOK = ToolSchema("look", "A screenshot.", {"type": "object", "properties": {}})


def _picture(shade: int, size: tuple[int, int] = (40, 30)) -> str:
    buffer = io.BytesIO()
    Image.new("RGB", size, (shade, 20, 30)).save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _image(data: str) -> dict:
    return {
        "type": "image_url",
        "image_url": {"url": f"data:image/png;base64,{data}"},
    }


class Talk:
    """A KT conversation on one provider, and what the model must see of it."""

    def __init__(self, workspace, cli: CliStandIn, **kwargs):
        self.provider = ClaudeCodeProvider(
            workspace=workspace,
            client_factory=cli.client,
            query_fn=cli.query,
            **kwargs,
        )
        self.messages: list[dict] = []
        self.said: list[tuple[str, ...]] = []

    def user(self, text: str, *pictures: str) -> None:
        content = [{"type": "text", "text": text}, *map(_image, pictures)]
        self.messages.append({"role": "user", "content": content if pictures else text})
        self.said += [("user", text), *(("picture", p) for p in pictures)]

    async def step(self) -> list[str]:
        """One model step; returns the calls it made."""
        chunks = [c async for c in self.provider.chat(self.messages, tools=[LOOK])]
        text, calls = "".join(chunks), self.provider.last_tool_calls
        msg = {"role": "assistant", "content": text}
        msg |= self.provider.last_assistant_extra_fields
        if calls:
            msg["tool_calls"] = [
                {
                    "id": c.id,
                    "type": "function",
                    "function": {"name": c.name, "arguments": c.arguments},
                }
                for c in calls
            ]
        self.messages.append(msg)
        self.said += [("assistant", text)] if text else []
        self.said += [("call", c.id) for c in calls]
        return [c.id for c in calls]

    def results(self, pictures: dict[str, str]) -> None:
        for call, picture in pictures.items():
            self.messages.append(
                {"role": "tool", "tool_call_id": call, "content": [_image(picture)]}
            )
            self.said += [("result", call), ("picture", picture)]

    async def idle(self) -> None:
        """Until the processes that were stopped have exited."""
        pool = self.provider._pool(create=False)
        if pool is not None:
            await pool.wait_closed()


def _count(texts: list, data: str) -> int:
    return sum(str(text).count(data) for text in texts)


def _files(workspace) -> set[str]:
    return {p.stem for p in workspace.project_dir.glob("*.jsonl")}


@pytest.mark.parametrize("keep_alive", [300, 0])
async def test_pictures_one_by_one_are_sent_once_and_never_written_by_kt(
    workspace, keep_alive
):
    calls = [[f"c{i}"] for i in range(25)]
    cli = CliStandIn(*calls, "All seen.")
    talk = Talk(workspace, cli, keep_alive=keep_alive)
    shots = [_picture(i) for i in range(26)]
    talk.user("Look around.", shots[25])
    for i in range(25):
        assert await talk.step() == [f"c{i}"]
        talk.results({f"c{i}": shots[i]})
        assert _files(workspace) == cli.files
    await talk.step()
    assert cli.request == talk.said[:-1]
    assert [_count(cli.prompts, shot) for shot in shots] == [1] * 26
    assert "".join(cli.written) == ""
    assert len(cli.processes) == (1 if keep_alive else 26)
    assert len(cli.files) == 1
    await talk.provider.close()
    assert _files(workspace) == set()


@pytest.mark.parametrize("keep_alive", [300, 0])
async def test_pictures_of_parallel_calls_are_written_once(workspace, keep_alive):
    pairs = [[f"a{i}", f"b{i}"] for i in range(12)]
    cli = CliStandIn(*pairs, "All seen.", "Bye.")
    talk = Talk(workspace, cli, keep_alive=keep_alive)
    shots = [_picture(i) for i in range(24)]
    talk.user("Look around.")
    for i, pair in enumerate(pairs):
        assert await talk.step() == pair
        talk.results(dict(zip(pair, shots[2 * i :])))
    await talk.step()
    assert cli.request == talk.said[:-1]
    talk.user("Thanks.")
    await talk.step()
    assert cli.request == talk.said[:-1]
    # One file for all processes, and KT adds each picture to it once.
    assert len(cli.files) == 1
    assert [_count(cli.written, shot) for shot in shots] == [1] * 24
    await talk.provider.close()
    assert _files(workspace) == set()


async def test_a_picture_that_is_too_large_is_resized_once_for_good(workspace):
    cli = CliStandIn(*[[f"c{i}"] for i in range(24)], "All seen.")
    talk = Talk(workspace, cli)
    talk.user("Look around.")
    for i in range(24):
        await talk.step()
        talk.results({f"c{i}": _picture(i, (3000, 1500))})
    await talk.step()
    sizes = [
        Image.open(io.BytesIO(base64.b64decode(said[1]))).size
        for said in cli.request
        if said[0] == "picture"
    ]
    # More than 20 pictures: the API takes none over 2000 px in one request.
    assert sizes == [(2000, 1000)] * 24
    assert len(cli.processes) == 1 and cli.written == []
    await talk.provider.close()


@pytest.mark.parametrize("keep_alive", [300, 0])
async def test_a_resumed_conversation_is_written_once(workspace, keep_alive):
    first = Talk(workspace, CliStandIn(["c1"], "One."), keep_alive=keep_alive)
    first.user("Look.")
    await first.step()
    first.results({"c1": _picture(1)})
    await first.step()
    await first.provider.close()

    cli = CliStandIn(["c2"], "Two.", "Three.")
    talk = Talk(workspace, cli, keep_alive=keep_alive)
    talk.messages, talk.said = first.messages, first.said
    talk.user("Again.")
    await talk.step()
    talk.results({"c2": _picture(2)})
    await talk.step()
    talk.user("And?")
    await talk.step()
    assert cli.request == talk.said[:-1]
    assert _count(cli.written, _picture(1)) == 1
    assert _count(cli.written, _picture(2)) == 0
    await talk.provider.close()
    assert _files(workspace) == set()


@pytest.mark.parametrize("keep_alive", [300, 0])
@pytest.mark.parametrize("change", ["compacted", "edited", "regenerated"])
async def test_a_changed_history_is_what_the_model_sees(workspace, keep_alive, change):
    cli = CliStandIn(["c1"], "One.", "Two.", ["c2"], "Three.")
    talk = Talk(workspace, cli, keep_alive=keep_alive)
    talk.user("Look.")
    await talk.step()
    talk.results({"c1": _picture(1)})
    await talk.step()
    talk.user("And now?")
    await talk.step()
    before = len("".join(cli.written))
    if change == "compacted":
        talk.messages, talk.said = [], []
        talk.user("Summary: one picture seen.", _picture(3))
    elif change == "edited":
        del talk.messages[-2:], talk.said[-2:]
        talk.user("What else?")
    else:
        del talk.messages[-1:], talk.said[-1:]
    await talk.step()
    assert cli.request == talk.said[:-1]
    talk.results({"c2": _picture(2)})
    await talk.step()
    assert cli.request == talk.said[:-1]
    # Nothing that was there before is written again.
    await talk.idle()
    assert len("".join(cli.written)) == before
    await talk.provider.close()
    assert _files(workspace) == set()


async def test_an_idle_process_exits_and_the_next_goes_on_with_its_file(workspace):
    cli = CliStandIn(["c1"], "One.", "Two.")
    talk = Talk(workspace, cli, keep_alive=0.02)
    talk.user("Look.")
    await talk.step()
    talk.results({"c1": _picture(1)})
    await talk.step()
    while cli.processes[-1].running:
        await asyncio.sleep(0.01)
    assert _files(workspace) == cli.files
    talk.user("Still there?")
    await talk.step()
    assert cli.request == talk.said[:-1]
    assert len(cli.files) == 1 and "".join(cli.written) == ""
    await talk.provider.close()


async def test_a_file_that_was_changed_or_removed_is_written_anew(workspace):
    cli = CliStandIn("One.", "Two.", "Three.")
    talk = Talk(workspace, cli, keep_alive=0)
    talk.user("Look.", _picture(1))
    for spoil in (lambda path: path.unlink(), lambda path: path.write_text("{}\n")):
        await talk.step()
        spoil(cli.processes[-1].path)
        talk.user("Go on.")
    await talk.step()
    assert cli.request == talk.said[:-1]
    await talk.provider.close()


async def test_a_second_conversation_leaves_the_file_of_the_first_alone(workspace):
    cli = CliStandIn("One.", "Aside.", "Two.")
    talk = Talk(workspace, cli)
    talk.user("Look.", _picture(1))
    await talk.step()
    aside = Talk(workspace, cli)
    aside.provider = talk.provider.fork()
    aside.messages, aside.said = list(talk.messages), list(talk.said)
    aside.messages[-1] = {"role": "assistant", "content": "Something else."}
    aside.said[-1] = ("assistant", "Something else.")
    aside.user("Another matter.")
    await aside.step()
    assert cli.request == aside.said[:-1]
    await aside.provider.close()
    talk.user("Go on.")
    await talk.step()
    assert cli.request == talk.said[:-1]
    assert _files(workspace) == {cli.processes[0].sid}
    # Written once, for the second conversation.
    assert _count(cli.written, _picture(1)) == 1
    await talk.provider.close()
    assert _files(workspace) == set()


async def test_only_files_of_ones_own_are_ever_removed(workspace):
    workspace.project_dir.mkdir(parents=True)
    foreign = workspace.project_dir / "0b7c9d1e-somebody-elses.jsonl"
    foreign.write_text("{}\n")
    os.utime(foreign, (time.time() - 10**7,) * 2)
    talk = Talk(workspace, CliStandIn("One."))
    talk.user("Hi.")
    await talk.step()
    await talk.provider.close()
    assert _files(workspace) == {foreign.stem}

    # A run that crashed: its files go a day later, and only they.
    crashed = Talk(workspace, cli := CliStandIn("Two."), keep_alive=0)
    crashed.messages = [*talk.messages, {"role": "user", "content": "More."}]
    await crashed.step()
    left = cli.processes[0].path
    assert workspace.sweep() == 0 and left.exists()
    os.utime(left, (time.time() - 2 * 86400,) * 2)
    assert workspace.sweep() == 1
    assert _files(workspace) == {foreign.stem}
