"""Unit tests for ``kt_claude_code.catalog`` and the preset sync script."""

import importlib.util
from pathlib import Path

import pytest
import yaml

from kt_claude_code import catalog
from kt_claude_code.catalog import (
    CONTEXT_GROUP,
    catalog_models,
    default_effort,
    fetch_models,
    fetch_server_info,
    presets_from_models,
    signed_out,
)

from tests.conftest import HANDSHAKE_MODELS, HandshakeClients

ROOT = Path(__file__).resolve().parents[3]
ALL_EFFORTS = ["low", "medium", "high", "xhigh", "max"]


def _model(value, resolved, efforts=ALL_EFFORTS):
    entry = {"value": value, "resolvedModel": resolved, "displayName": value}
    if efforts:
        entry["supportedEffortLevels"] = efforts
    return entry


# Shape of ``get_server_info()["models"]`` as the CLI reported it (2026-10).
HANDSHAKE = [
    _model("default", "claude-opus-5-5"),
    _model("opus", "claude-opus-5-5"),
    _model("fable", "claude-fable-5-1"),
    _model("sonnet", "claude-sonnet-5-5"),
    _model("haiku", "claude-haiku-5-5"),
    _model("claude-haiku-4-5-20251001", "claude-haiku-4-5-20251001", efforts=None),
    _model("claude-sonnet-5", "claude-sonnet-5"),
    _model("claude-opus-5", "claude-opus-5"),
    _model("claude-fable-5", "claude-fable-5"),
    _model("claude-opus-4-8", "claude-opus-4-8"),
    _model("claude-opus-4-6", "claude-opus-4-6", ["low", "medium", "high", "max"]),
    _model("claude-mythos-5-1", "claude-mythos-5-1"),
]


def _by_name(presets):
    return {p["name"]: p for p in presets}


class TestPresetsFromModels:
    def test_aliases_then_versions_newest_first(self):
        names = [p["name"] for p in presets_from_models(HANDSHAKE)]
        assert names == [
            "claude-code-opus",
            "claude-code-fable",
            "claude-code-sonnet",
            "claude-code-haiku",
            "claude-code-opus-5.5",
            "claude-code-opus-5",
            "claude-code-fable-5.1",
            "claude-code-fable-5",
            "claude-code-sonnet-5.5",
            "claude-code-sonnet-5",
            "claude-code-haiku-5.5",
        ]

    def test_aliases_keep_the_alias_and_versions_pin_the_id(self):
        presets = _by_name(presets_from_models(HANDSHAKE))
        assert presets["claude-code-opus"]["model"] == "opus"
        assert presets["claude-code-fable-5.1"]["model"] == "claude-fable-5-1"
        assert all(p["provider"] == "claude-code" for p in presets.values())

    def test_unlisted_families_and_older_majors_are_left_out(self):
        names = {p["name"] for p in presets_from_models(HANDSHAKE)}
        assert not any("mythos" in n or n.endswith("-4.8") for n in names)
        older = {p["name"] for p in presets_from_models(HANDSHAKE, min_major=4)}
        assert {"claude-code-opus-4.8", "claude-code-opus-4.6"} <= older
        # Dated ids are not a plain version and stay out.
        assert not any("haiku-4" in n for n in older)

    def test_effort_group_follows_each_model(self):
        presets = _by_name(presets_from_models(HANDSHAKE, min_major=4))
        opus = presets["claude-code-opus-5.5"]
        assert opus["reasoning_effort"] == "high"
        assert list(opus["variation_groups"]["reasoning"]) == ALL_EFFORTS
        assert opus["variation_groups"]["reasoning"]["max"] == {
            "reasoning_effort": "max"
        }
        old = presets["claude-code-opus-4.6"]["variation_groups"]["reasoning"]
        assert "xhigh" not in old

    def test_context_defaults_to_the_full_window_with_smaller_options(self):
        preset = presets_from_models(HANDSHAKE)[0]
        assert preset["max_context"] == 1_000_000
        assert preset["variation_groups"]["context"] == CONTEXT_GROUP
        assert preset["variation_groups"]["context"] is not CONTEXT_GROUP

    def test_model_without_effort_gets_no_reasoning_group(self):
        presets = presets_from_models(
            [_model("haiku", "claude-haiku-5-5", efforts=None)]
        )
        assert [p["name"] for p in presets] == [
            "claude-code-haiku",
            "claude-code-haiku-5.5",
        ]
        for preset in presets:
            assert "reasoning_effort" not in preset
            assert set(preset["variation_groups"]) == {"context"}


class TestCatalogModels:
    def test_aliases_keep_the_alias_and_every_entry_yields_its_exact_id(self):
        models = catalog_models(HANDSHAKE_MODELS)
        assert [(m.model, m.alias) for m in models] == [
            ("opus", True),
            ("fable", True),
            ("sonnet", True),
            ("haiku", True),
            ("claude-opus-5-5", False),
            ("claude-opus-5", False),
            ("claude-fable-5-2", False),
            ("claude-fable-5-1", False),
            ("claude-sonnet-5-5", False),
            ("claude-sonnet-5", False),
            ("claude-haiku-5-5", False),
        ]

    def test_names_come_from_the_exact_entry_else_the_version(self):
        names = {m.model: m.name for m in catalog_models(HANDSHAKE_MODELS)}
        assert names["opus"] == "Opus (newest)"
        assert names["fable"] == "Fable (newest)"
        # Listed under its own id: the CLI's display name.
        assert names["claude-fable-5-2"] == "Fable 5.2"
        # Reached only through ``default`` / ``opus``: never "Default (recommended)".
        assert names["claude-opus-5-5"] == "Opus 5.5"

    def test_efforts_follow_each_entry(self):
        models = {m.model: m for m in catalog_models(HANDSHAKE_MODELS, min_major=4)}
        assert models["opus"].efforts == tuple(ALL_EFFORTS)
        assert models["claude-opus-4-6"].efforts == ("low", "high", "max")
        assert all(isinstance(m.efforts, tuple) for m in models.values())

    def test_preset_names_match_the_shipped_scheme(self):
        names = [m.preset_name for m in catalog_models(HANDSHAKE_MODELS)]
        assert names == [p["name"] for p in presets_from_models(HANDSHAKE_MODELS)]
        assert names[0] == "claude-code-opus" and "claude-code-fable-5.2" in names

    def test_default_effort_is_high_else_the_top_level(self):
        assert default_effort(("low", "high", "max")) == "high"
        assert default_effort(("low", "medium")) == "medium"

    def test_an_empty_or_foreign_list_has_no_models(self):
        assert catalog_models([]) == []
        assert catalog_models([{"value": "default"}, {"value": "x-1"}]) == []


class TestFetchModels:
    async def test_reads_the_handshake_without_tools_or_settings(self, monkeypatch):
        fake = HandshakeClients()
        monkeypatch.setattr(catalog, "ClaudeSDKClient", fake)
        models = await fetch_models("/some/cwd")
        assert models == HANDSHAKE_MODELS
        [options] = fake.options
        assert options.cwd == "/some/cwd"
        assert (options.tools, options.setting_sources) == ([], [])
        assert fake.closed == 1

    async def test_a_handshake_without_models_is_empty(self, monkeypatch):
        monkeypatch.setattr(catalog, "ClaudeSDKClient", HandshakeClients(models=[]))
        assert await fetch_models("/x") == []

    async def test_server_info_is_the_whole_handshake(self, monkeypatch):
        fake = HandshakeClients(account={"tokenSource": "none"})
        monkeypatch.setattr(catalog, "ClaudeSDKClient", fake)
        info = await fetch_server_info("/x")
        assert info["models"] == HANDSHAKE_MODELS
        assert signed_out(info)

    async def test_no_handshake_answer_is_an_empty_dict(self, monkeypatch):
        fake = HandshakeClients()
        monkeypatch.setattr(catalog, "ClaudeSDKClient", fake)
        monkeypatch.setattr(fake, "get_server_info", _none, raising=False)
        assert await fetch_server_info("/x") == {}
        assert await fetch_models("/x") == []


async def _none():
    return None


class TestSignedOut:
    @pytest.mark.parametrize(
        ("account", "expected"),
        [
            ({"tokenSource": "none", "apiProvider": "firstParty"}, True),
            ({"tokenSource": "none"}, True),
            ({"apiProvider": "firstParty", "subscriptionType": "max"}, False),
            ({"tokenSource": "ANTHROPIC_API_KEY"}, False),
            ({"tokenSource": "none", "apiProvider": "bedrock"}, False),
            (None, False),
        ],
    )
    def test_only_a_first_party_cli_without_a_token(self, account, expected):
        assert signed_out({"account": account}) is expected
        assert signed_out({}) is False


class TestSyncScript:
    @pytest.fixture
    def sync(self):
        spec = importlib.util.spec_from_file_location(
            "sync_models", ROOT / "scripts" / "sync_models.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_render_replaces_only_the_presets_section(self, sync):
        old = "name: x\nllm_backends:\n  - name: b\n\nllm_presets:\n  - name: old\n"
        new = sync.render(old, presets_from_models(HANDSHAKE[:2]))
        data = yaml.safe_load(new)
        assert data["llm_backends"] == [{"name": "b"}]
        assert [p["name"] for p in data["llm_presets"]] == [
            "claude-code-opus",
            "claude-code-opus-5.5",
        ]
        assert "&id" not in new

    def test_render_refuses_a_manifest_without_presets(self, sync):
        with pytest.raises(SystemExit):
            sync.render("name: x\n", [])

    def test_shipped_manifest_has_no_yaml_aliases(self):
        text = (ROOT / "kohaku.yaml").read_text(encoding="utf-8")
        assert "&id" not in text
        assert yaml.safe_load(text)["llm_presets"]

    def test_backend_opts_into_model_discovery(self):
        manifest = yaml.safe_load((ROOT / "kohaku.yaml").read_text(encoding="utf-8"))
        [backend] = manifest["llm_backends"]
        assert backend["name"] == "claude-code"
        assert backend["model_discovery"] is True
