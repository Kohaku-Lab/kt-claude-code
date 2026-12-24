"""The model list KohakuTerrarium's provider-models picker shows for this backend.

The list comes from the signed-in CLI's handshake (no model call). Starting
the CLI takes seconds, so each list is kept in process for a while and one
handshake answers every caller waiting for it.
"""

import asyncio
import dataclasses
import time
import weakref
from collections.abc import Awaitable, Callable
from typing import Any

from claude_agent_sdk import CLINotFoundError

from kohakuterrarium.utils.logging import get_logger

from kt_claude_code import catalog
from kt_claude_code.catalog import (
    CONTEXT_WINDOW,
    CatalogModel,
    catalog_models,
    default_effort,
    signed_out,
)
from kt_claude_code.cli import login_hint
from kt_claude_code.errors import missing_cli_error, signed_out_error

logger = get_logger(__name__)

CACHE_SECONDS = 600.0
FETCH_TIMEOUT = 90.0
_REASON_CHARS = 200


class ModelListError(RuntimeError):
    """The CLI could not report a usable model list."""


def suggested_preset(model: CatalogModel) -> dict[str, Any]:
    """Preset fields KT's preset draft takes over for ``model``."""
    preset: dict[str, Any] = {"context_window": CONTEXT_WINDOW}
    if model.efforts:
        preset["reasoning_effort"] = default_effort(model.efforts)
        preset["variation_groups"] = {
            "reasoning": {e: {"reasoning_effort": e} for e in model.efforts}
        }
    return preset


def discovered_models(models: list[CatalogModel], model_type: type) -> list[Any]:
    """``models`` as KT's ``DiscoveredModel``; a preset only where KT accepts one."""
    accepts_preset = any(f.name == "preset" for f in dataclasses.fields(model_type))
    found = []
    for model in models:
        fields: dict[str, Any] = {
            "id": model.model,
            "name": model.name,
            "max_context": CONTEXT_WINDOW,
            "reasoning_levels": model.efforts,
        }
        if accepts_preset:
            fields["preset"] = suggested_preset(model)
        found.append(model_type(**fields))
    return found


def _reason(exc: BaseException) -> str:
    """The exception type and the first line of its message, shortened."""
    lines = str(exc).strip().splitlines()
    text = lines[0][:_REASON_CHARS] if lines else ""
    return f"{type(exc).__name__}: {text}" if text else type(exc).__name__


class ModelListCache:
    """Handshake model lists per CLI working directory, kept for ``ttl`` seconds."""

    def __init__(
        self,
        fetch: Callable[[str], Awaitable[dict[str, Any]]] | None = None,
        *,
        ttl: float = CACHE_SECONDS,
        timeout: float = FETCH_TIMEOUT,
        clock: Callable[[], float] = time.monotonic,
    ):
        self._fetch = fetch
        self.ttl = ttl
        self.timeout = timeout
        self._clock = clock
        self._lists: dict[str, tuple[float, list[CatalogModel]]] = {}
        # In-flight handshakes per event loop, by working directory.
        self._pending: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()

    def clear(self) -> None:
        self._lists.clear()

    async def get(self, cwd: str) -> list[CatalogModel]:
        """The cached list for ``cwd``, or a fresh one shared with concurrent callers."""
        cached = self._lists.get(cwd)
        if cached is not None and self._clock() < cached[0]:
            return list(cached[1])
        pending = self._pending.setdefault(asyncio.get_running_loop(), {})
        task = pending.get(cwd)
        if task is None:
            task = asyncio.create_task(self._load(cwd))
            pending[cwd] = task
            task.add_done_callback(lambda done: self._settle(pending, cwd, done))
        return list(await asyncio.shield(task))

    @staticmethod
    def _settle(pending: dict[str, asyncio.Task], cwd: str, task: asyncio.Task):
        if pending.get(cwd) is task:
            del pending[cwd]
        if not task.cancelled():
            task.exception()

    async def _load(self, cwd: str) -> list[CatalogModel]:
        fetch = self._fetch or catalog.fetch_server_info
        try:
            info = await asyncio.wait_for(fetch(cwd), self.timeout)
        except asyncio.TimeoutError as exc:
            raise self._failed(
                "Claude Code did not report its models in time", exc
            ) from exc
        except CLINotFoundError as exc:
            missing = missing_cli_error(exc).refusal
            raise self._failed("Claude Code CLI not found", exc, missing) from exc
        except Exception as exc:
            stated = getattr(exc, "refusal", None)
            message = "Claude Code could not report its models"
            raise self._failed(message, exc, stated) from exc
        if signed_out(info):
            unknown = signed_out_error()
            raise self._failed(str(unknown), refusal=unknown.refusal)
        models = catalog_models(list(info.get("models") or []))
        if not models:
            raise self._failed(f"Claude Code reported no usable models. {login_hint()}")
        self._lists[cwd] = (self._clock() + self.ttl, models)
        return models

    @staticmethod
    def _failed(
        message: str,
        exc: BaseException | None = None,
        refusal: dict[str, str] | None = None,
    ) -> ModelListError:
        reason = _reason(exc) if exc is not None else ""
        logger.warning(
            "Claude Code model list unavailable", error=message, reason=reason
        )
        error = ModelListError(f"{message} ({reason})" if reason else message)
        # What KohakuTerrarium 3.0 tells the user in place of this text.
        error.refusal = refusal  # type: ignore[attr-defined]
        return error


MODEL_LISTS = ModelListCache()


async def list_models(cwd: str, cache: ModelListCache = MODEL_LISTS) -> list[Any]:
    """KT's ``DiscoveredModel`` list for the CLI started in ``cwd``."""
    # Optional: only KohakuTerrarium 2.2.3+ has model discovery, and only it calls this.
    from kohakuterrarium.llm.discovery import DiscoveredModel

    return discovered_models(await cache.get(cwd), DiscoveredModel)
