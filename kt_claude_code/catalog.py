"""Read the CLI's model list: the models it accepts and the presets made from them.

The list comes from the CLI handshake (``get_server_info()["models"]``); each
entry names a model, what it resolves to, and the effort levels it accepts.
:func:`catalog_models` is the one reading of that list; the ``llm_presets:``
entries of ``kohaku.yaml`` and the model list KT discovers both come from it.
"""

import re
from dataclasses import dataclass, replace
from typing import Any

from claude_agent_sdk import ClaudeAgentOptions, ClaudeSDKClient, ProcessError

from kt_claude_code.errors import broken_cli_error
from kt_claude_code.options import Stderr

FAMILIES = ("opus", "fable", "sonnet", "haiku")
PRESET_PREFIX = "claude-code"
DEFAULT_EFFORT = "high"
MIN_MAJOR = 5
CONTEXT_WINDOW = 1_000_000
# KT compacts at ``max_context * threshold``; smaller values compact earlier.
CONTEXT_GROUP: dict[str, dict[str, int]] = {
    "200k": {"max_context": 200_000},
    "400k": {"max_context": 400_000},
    "700k": {"max_context": 700_000},
    "1m": {"max_context": 1_000_000},
}
_MODEL_ID = re.compile(
    r"^claude-(?P<family>[a-z]+)-(?P<major>\d+)(?:-(?P<minor>\d+))?$"
)


@dataclass(frozen=True)
class CatalogModel:
    """One value the CLI accepts as ``model``: a family alias or an exact version."""

    model: str
    family: str
    version: str
    efforts: tuple[str, ...]
    name: str
    alias: bool

    @property
    def preset_name(self) -> str:
        if self.alias:
            return f"{PRESET_PREFIX}-{self.family}"
        return f"{PRESET_PREFIX}-{self.family}-{self.version}"


async def fetch_server_info(cwd: str) -> dict[str, Any]:
    """The CLI's handshake answer (starts the CLI in ``cwd``, no model call)."""
    stderr = Stderr()
    options = ClaudeAgentOptions(tools=[], setting_sources=[], cwd=cwd, stderr=stderr)
    try:
        async with ClaudeSDKClient(options) as client:
            info = await client.get_server_info()
    except ProcessError as exc:
        raise broken_cli_error(exc, stderr.last) from exc
    return info if isinstance(info, dict) else {}


async def fetch_models(cwd: str) -> list[dict[str, Any]]:
    """The model list the signed-in CLI reports (starts the CLI, no model call)."""
    return list((await fetch_server_info(cwd)).get("models") or [])


def signed_out(info: dict[str, Any]) -> bool:
    """True when the handshake reports no Anthropic credential for a first-party CLI.

    Bedrock / Vertex / Foundry set-ups use their own credentials and never count.
    """
    account = info.get("account")
    if not isinstance(account, dict):
        return False
    first_party = account.get("apiProvider", "firstParty") == "firstParty"
    return first_party and account.get("tokenSource") == "none"


def default_effort(efforts: tuple[str, ...] | list[str]) -> str:
    """The effort a preset starts at: ``high`` when offered, else the top level."""
    return DEFAULT_EFFORT if DEFAULT_EFFORT in efforts else efforts[-1]


def _version(model_id: str, min_major: int) -> tuple[str, str] | None:
    """``(family, "5.5")`` for a public model id at ``min_major`` or later."""
    match = _MODEL_ID.match(model_id)
    if not match or match["family"] not in FAMILIES:
        return None
    if int(match["major"]) < min_major:
        return None
    version = match["major"] + (f".{match['minor']}" if match["minor"] else "")
    return match["family"], version


def catalog_models(
    models: list[dict[str, Any]], min_major: int = MIN_MAJOR
) -> list[CatalogModel]:
    """Family aliases (newest version) first, then each exact version newest first.

    An alias keeps the CLI's alias as ``model``; every listed entry, aliases
    included, also yields the exact id it resolves to.
    """
    aliases: dict[str, CatalogModel] = {}
    versions: dict[str, CatalogModel] = {}
    labels: dict[str, str] = {}
    for entry in models:
        value = str(entry.get("value") or "")
        resolved = str(entry.get("resolvedModel") or value)
        found = _version(resolved, min_major)
        if found is None:
            continue
        family, version = found
        efforts = tuple(entry.get("supportedEffortLevels") or ())
        if value == family:
            aliases[family] = CatalogModel(
                family,
                family,
                version,
                efforts,
                f"{family.title()} (newest)",
                alias=True,
            )
        if value == resolved and entry.get("displayName"):
            labels.setdefault(resolved, str(entry["displayName"]))
        versions.setdefault(
            resolved,
            CatalogModel(
                resolved,
                family,
                version,
                efforts,
                f"{family.title()} {version}",
                alias=False,
            ),
        )
    exact = [
        replace(m, name=labels[m.model]) if m.model in labels else m
        for m in versions.values()
    ]
    ordered = [aliases[f] for f in FAMILIES if f in aliases]
    return ordered + sorted(exact, key=_sort_key, reverse=True)


def _sort_key(model: CatalogModel) -> tuple[int, tuple[int, ...]]:
    return (
        -FAMILIES.index(model.family),
        tuple(int(part) for part in model.version.split(".")),
    )


def _preset(model: CatalogModel) -> dict[str, Any]:
    preset: dict[str, Any] = {
        "name": model.preset_name,
        "provider": PRESET_PREFIX,
        "model": model.model,
        "max_context": CONTEXT_WINDOW,
    }
    groups: dict[str, Any] = {}
    if model.efforts:
        preset["reasoning_effort"] = default_effort(model.efforts)
        groups["reasoning"] = {e: {"reasoning_effort": e} for e in model.efforts}
    groups["context"] = {k: dict(v) for k, v in CONTEXT_GROUP.items()}
    preset["variation_groups"] = groups
    return preset


def presets_from_models(
    models: list[dict[str, Any]], min_major: int = MIN_MAJOR
) -> list[dict[str, Any]]:
    """``llm_presets:`` entries, one per :func:`catalog_models` entry."""
    return [_preset(model) for model in catalog_models(models, min_major)]
