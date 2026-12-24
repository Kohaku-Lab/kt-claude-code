"""Unit tests for ``kt_claude_code.discovery``: the model list KT discovers."""

import asyncio
import dataclasses

import pytest
from claude_agent_sdk import CLINotFoundError

from kt_claude_code import catalog, discovery
from kt_claude_code.catalog import CONTEXT_WINDOW, catalog_models
from kt_claude_code.discovery import (
    MODEL_LISTS,
    ModelListCache,
    ModelListError,
    discovered_models,
    list_models,
    suggested_preset,
)
from kt_claude_code.provider import ClaudeCodeProvider

from tests.conftest import HANDSHAKE_MODELS, HandshakeClients

# KohakuTerrarium before 2.2.3 has no model discovery and never calls it.
kt_discovery = pytest.importorskip("kohakuterrarium.llm.discovery")
DiscoveredModel = kt_discovery.DiscoveredModel

ALL_EFFORTS = ("low", "medium", "high", "xhigh", "max")


@dataclasses.dataclass(frozen=True)
class ReleasedDiscoveredModel:
    """``DiscoveredModel`` as KohakuTerrarium 2.2.3 / 2.2.4 define it (no preset)."""

    id: str
    name: str = ""
    max_context: int | None = None
    max_output: int | None = None
    input_modalities: tuple[str, ...] = ()
    output_modalities: tuple[str, ...] = ()
    reasoning_levels: tuple[str, ...] = ()


@dataclasses.dataclass(frozen=True)
class PresetDiscoveredModel(ReleasedDiscoveredModel):
    """``DiscoveredModel`` of a KohakuTerrarium build that takes package presets."""

    preset: dict | None = None


def _accepts_preset(model_type) -> bool:
    return any(f.name == "preset" for f in dataclasses.fields(model_type))


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class Fetch:
    """A scripted ``fetch_server_info``: each call takes the next answer.

    A list answers as the handshake's ``models``.
    """

    def __init__(self, *answers, gate: asyncio.Event | None = None):
        self.answers = list(answers)
        self.gate = gate
        self.calls: list[str] = []

    async def __call__(self, cwd: str):
        self.calls.append(cwd)
        if self.gate is not None:
            await self.gate.wait()
        answer = self.answers.pop(0)
        if isinstance(answer, BaseException):
            raise answer
        return {"models": answer} if isinstance(answer, list) else answer


class Warnings:
    def __init__(self):
        self.records: list[tuple[str, dict]] = []

    def warning(self, msg, **kwargs):
        self.records.append((msg, kwargs))


@pytest.fixture
def warnings(monkeypatch):
    recorder = Warnings()
    monkeypatch.setattr(discovery, "logger", recorder)
    return recorder


@pytest.fixture(autouse=True)
def fresh_model_lists():
    MODEL_LISTS.clear()
    yield
    MODEL_LISTS.clear()


class TestDiscoveredModels:
    def test_maps_aliases_and_exact_ids_with_names_efforts_and_window(self):
        models = discovered_models(
            catalog_models(HANDSHAKE_MODELS), PresetDiscoveredModel
        )
        by_id = {m.id: m for m in models}
        assert [m.id for m in models][:4] == ["opus", "fable", "sonnet", "haiku"]
        assert {"claude-opus-5-5", "claude-fable-5-2", "claude-sonnet-5"} <= set(by_id)
        # Never a value the CLI would not take as ``model`` from this backend.
        assert not {"default", "claude-mythos-5-1", "claude-opus-4-6"} & set(by_id)
        assert by_id["opus"].name == "Opus (newest)"
        assert by_id["claude-fable-5-2"].name == "Fable 5.2"
        assert all(m.max_context == CONTEXT_WINDOW for m in models)
        assert by_id["haiku"].reasoning_levels == ALL_EFFORTS
        assert all(isinstance(m, PresetDiscoveredModel) for m in models)

    def test_suggests_effort_reasoning_group_and_window_without_a_context_group(self):
        [model] = discovered_models(
            catalog_models(HANDSHAKE_MODELS[1:2]), PresetDiscoveredModel
        )[:1]
        assert model.preset == {
            "context_window": CONTEXT_WINDOW,
            "reasoning_effort": "high",
            "variation_groups": {
                "reasoning": {e: {"reasoning_effort": e} for e in ALL_EFFORTS}
            },
        }
        assert "context" not in model.preset["variation_groups"]

    def test_suggestion_follows_the_reported_levels(self):
        entry = {
            "value": "claude-opus-5-9",
            "resolvedModel": "claude-opus-5-9",
            "supportedEffortLevels": ["low", "medium"],
        }
        [model] = catalog_models([entry])
        preset = suggested_preset(model)
        assert preset["reasoning_effort"] == "medium"
        assert list(preset["variation_groups"]["reasoning"]) == ["low", "medium"]

    def test_model_without_efforts_suggests_only_the_window(self):
        entry = {"value": "claude-haiku-5-9", "resolvedModel": "claude-haiku-5-9"}
        [model] = discovered_models(catalog_models([entry]), PresetDiscoveredModel)
        assert model.reasoning_levels == ()
        assert model.preset == {"context_window": CONTEXT_WINDOW}

    def test_released_framework_without_preset_gets_no_preset(self):
        models = discovered_models(
            catalog_models(HANDSHAKE_MODELS), ReleasedDiscoveredModel
        )
        assert models and all(type(m) is ReleasedDiscoveredModel for m in models)
        assert not any(hasattr(m, "preset") for m in models)
        assert models[0].reasoning_levels == ALL_EFFORTS

    def test_suggestions_are_independent_copies(self):
        models = discovered_models(
            catalog_models(HANDSHAKE_MODELS), PresetDiscoveredModel
        )
        models[0].preset["variation_groups"]["reasoning"].clear()
        assert models[1].preset["variation_groups"]["reasoning"]


class TestModelListCache:
    async def test_second_call_within_ttl_uses_the_cached_list(self):
        clock = Clock()
        fetch = Fetch(HANDSHAKE_MODELS, HANDSHAKE_MODELS[:2])
        cache = ModelListCache(fetch, ttl=600, clock=clock)
        first = await cache.get("/ws")
        clock.now += 599
        assert await cache.get("/ws") == first
        assert fetch.calls == ["/ws"]
        clock.now += 1
        refreshed = await cache.get("/ws")
        assert [m.model for m in refreshed] == ["opus", "claude-opus-5-5"]
        assert fetch.calls == ["/ws", "/ws"]

    async def test_each_working_directory_has_its_own_list(self):
        fetch = Fetch(HANDSHAKE_MODELS, HANDSHAKE_MODELS[:2])
        cache = ModelListCache(fetch)
        assert len(await cache.get("/a")) > 2
        assert len(await cache.get("/b")) == 2
        assert fetch.calls == ["/a", "/b"]

    async def test_callers_get_a_copy_of_the_cached_list(self):
        cache = ModelListCache(Fetch(HANDSHAKE_MODELS))
        first = await cache.get("/ws")
        first.clear()
        assert await cache.get("/ws")

    async def test_concurrent_callers_share_one_handshake(self):
        gate = asyncio.Event()
        fetch = Fetch(HANDSHAKE_MODELS, gate=gate)
        cache = ModelListCache(fetch)
        waiters = [asyncio.create_task(cache.get("/ws")) for _ in range(5)]
        await asyncio.sleep(0)
        gate.set()
        lists = await asyncio.gather(*waiters)
        assert fetch.calls == ["/ws"]
        assert all(lst == lists[0] for lst in lists)

    async def test_a_cancelled_caller_does_not_cancel_the_shared_handshake(self):
        gate = asyncio.Event()
        fetch = Fetch(HANDSHAKE_MODELS, gate=gate)
        cache = ModelListCache(fetch)
        leaving = asyncio.create_task(cache.get("/ws"))
        staying = asyncio.create_task(cache.get("/ws"))
        await asyncio.sleep(0)
        leaving.cancel()
        await asyncio.sleep(0)
        gate.set()
        assert len(await staying) > 4
        assert leaving.cancelled()
        assert len(await cache.get("/ws")) > 4
        assert fetch.calls == ["/ws"]

    async def test_a_failure_reaches_every_waiter_and_is_not_cached(self, warnings):
        gate = asyncio.Event()
        fetch = Fetch(RuntimeError("boom"), HANDSHAKE_MODELS, gate=gate)
        cache = ModelListCache(fetch)
        waiters = [asyncio.create_task(cache.get("/ws")) for _ in range(3)]
        await asyncio.sleep(0)
        gate.set()
        results = await asyncio.gather(*waiters, return_exceptions=True)
        assert all(isinstance(r, ModelListError) for r in results)
        # One handshake, one log line, then the next call tries again.
        assert len(warnings.records) == 1
        assert len(await cache.get("/ws")) > 4
        assert fetch.calls == ["/ws", "/ws"]

    async def test_missing_cli_is_a_clear_error(self, warnings):
        cache = ModelListCache(Fetch(CLINotFoundError("no claude")))
        with pytest.raises(ModelListError, match="Claude Code CLI not found") as told:
            await cache.get("/ws")
        assert told.value.refusal["kind"] == "program"
        [(msg, fields)] = warnings.records
        assert msg == "Claude Code model list unavailable"
        assert fields["reason"].startswith("CLINotFoundError: ")

    async def test_no_usable_models_points_to_sign_in(self, warnings):
        cache = ModelListCache(Fetch([{"value": "default"}]))
        with pytest.raises(ModelListError, match="auth login"):
            await cache.get("/ws")
        assert warnings.records[0][1]["reason"] == ""

    async def test_a_signed_out_cli_points_to_sign_in(self, warnings):
        signed_out = {
            "models": HANDSHAKE_MODELS,
            "account": {"tokenSource": "none", "apiProvider": "firstParty"},
        }
        cache = ModelListCache(Fetch(signed_out, HANDSHAKE_MODELS))
        with pytest.raises(ModelListError, match="not signed in.*auth login") as told:
            await cache.get("/ws")
        assert told.value.refusal["kind"] == "sign_in"
        # Not cached: signing in and asking again works.
        assert len(await cache.get("/ws")) > 4

    async def test_cloud_provider_credentials_are_not_signed_out(self):
        bedrock = {
            "models": HANDSHAKE_MODELS,
            "account": {"tokenSource": "none", "apiProvider": "bedrock"},
        }
        assert len(await ModelListCache(Fetch(bedrock)).get("/ws")) > 4

    async def test_a_hung_handshake_times_out(self, warnings):
        cache = ModelListCache(Fetch(HANDSHAKE_MODELS, gate=asyncio.Event()))
        cache.timeout = 0.01
        with pytest.raises(ModelListError, match="in time"):
            await cache.get("/ws")

    async def test_logged_reason_is_one_short_line(self, warnings):
        noisy = RuntimeError("first line " + "x" * 500 + "\nsecond line")
        cache = ModelListCache(Fetch(noisy))
        with pytest.raises(ModelListError) as caught:
            await cache.get("/ws")
        reason = warnings.records[0][1]["reason"]
        assert "second line" not in reason and "second line" not in str(caught.value)
        assert len(reason) <= len("RuntimeError: ") + 200


class TestListModels:
    async def test_lists_through_the_handshake_in_the_given_cwd(self, monkeypatch):
        fake = HandshakeClients()
        monkeypatch.setattr(catalog, "ClaudeSDKClient", fake)
        models = await list_models("/ws")
        assert [o.cwd for o in fake.options] == ["/ws"]
        # The installed framework's own class, with a preset only where it has one.
        assert type(models[0]) is DiscoveredModel
        assert (models[0].id, models[0].name) == ("opus", "Opus (newest)")
        assert models[0].max_context == CONTEXT_WINDOW
        assert models[0].reasoning_levels == ALL_EFFORTS
        if _accepts_preset(DiscoveredModel):
            assert models[0].preset["reasoning_effort"] == "high"
        else:
            assert not hasattr(models[0], "preset")
        await list_models("/ws")
        assert len(fake.options) == 1

    async def test_framework_without_preset_field(self, monkeypatch):
        monkeypatch.setattr(catalog, "ClaudeSDKClient", HandshakeClients())
        monkeypatch.setattr(kt_discovery, "DiscoveredModel", ReleasedDiscoveredModel)
        models = await list_models("/ws")
        assert type(models[0]) is ReleasedDiscoveredModel
        assert models[0].reasoning_levels == ALL_EFFORTS

    async def test_framework_with_preset_field(self, monkeypatch):
        monkeypatch.setattr(catalog, "ClaudeSDKClient", HandshakeClients())
        monkeypatch.setattr(kt_discovery, "DiscoveredModel", PresetDiscoveredModel)
        models = await list_models("/ws")
        assert type(models[0]) is PresetDiscoveredModel
        assert set(models[0].preset["variation_groups"]) == {"reasoning"}

    async def test_provider_hook_uses_the_provider_workspace(
        self, monkeypatch, isolated_homes
    ):
        fake = HandshakeClients()
        monkeypatch.setattr(catalog, "ClaudeSDKClient", fake)
        models = await ClaudeCodeProvider.discover_models(None)
        expected = (isolated_homes / "kt" / "claude-code" / "workspace").resolve()
        assert [o.cwd for o in fake.options] == [str(expected)]
        # The same directory a chat step starts the CLI in.
        assert ClaudeCodeProvider()._workspace.cwd == str(expected)
        assert {"opus", "claude-opus-5-5"} <= {m.id for m in models}

    async def test_provider_hook_raises_when_the_cli_cannot_start(
        self, monkeypatch, warnings
    ):
        monkeypatch.setattr(
            catalog, "ClaudeSDKClient", HandshakeClients(error=CLINotFoundError("x"))
        )
        with pytest.raises(ModelListError, match="not found"):
            await ClaudeCodeProvider.discover_models(None)
