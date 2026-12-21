"""Fit the inline images of a transcript to the API's per-request image limits."""

import base64
import binascii
import hashlib
import io
import threading
from collections import OrderedDict
from typing import Any

from PIL import Image, ImageOps

from kohakuterrarium.llm.anthropic.images import prepare_anthropic_images
from kohakuterrarium.utils.logging import get_logger

logger = get_logger(__name__)

# The CLI refuses an image whose base64 text is longer than this.
IMAGE_BASE64_LIMIT = 5 * 1024 * 1024
# Encoded size a shrunk image is held to; its base64 text stays under the limit.
_TARGET_BYTES = 3_500_000
_SIDES = (4000, 3000, 2000, 1400, 1000, 700)
_QUALITIES = (90, 80, 65)
_CACHE_ENTRIES = 32
_CACHE_BYTES = 64 * 1024**2

_COUNTED = {"type": "image", "source": {"type": "url", "url": ""}}

_cache: OrderedDict[bytes, dict[str, Any]] = OrderedDict()
_cache_lock = threading.Lock()


def count_images(content: Any) -> int:
    """Images in message ``content``, including those nested in tool results."""
    if not isinstance(content, list):
        return 0
    total = 0
    for block in content:
        if not isinstance(block, dict):
            continue
        if block.get("type") == "image":
            total += 1
        elif block.get("type") == "tool_result":
            total += count_images(block.get("content"))
    return total


def _encode(image: Image.Image, has_alpha: bool) -> tuple[bytes, str] | None:
    """``image`` encoded within ``_TARGET_BYTES``, or ``None`` at this size."""
    if has_alpha:
        output = io.BytesIO()
        image.save(output, format="PNG", optimize=True)
        data = output.getvalue()
        return (data, "image/png") if len(data) <= _TARGET_BYTES else None
    for quality in _QUALITIES:
        output = io.BytesIO()
        image.save(output, format="JPEG", quality=quality, optimize=True)
        if output.tell() <= _TARGET_BYTES:
            return output.getvalue(), "image/jpeg"
    return None


def _shrink(data: str) -> tuple[bytes, str] | None:
    """A smaller encoding of base64 image ``data``; ``None`` when there is none."""
    try:
        raw = base64.b64decode(data, validate=True)
        with Image.open(io.BytesIO(raw)) as source:
            source.draft("RGB", (_SIDES[0], _SIDES[0]))
            image = ImageOps.exif_transpose(source)
            has_alpha = "A" in image.getbands() or "transparency" in image.info
            image = image.convert("RGBA" if has_alpha else "RGB")
        if has_alpha and image.getchannel("A").getextrema() == (255, 255):
            image = image.convert("RGB")
            has_alpha = False
        for side in _SIDES:
            image.thumbnail((side, side), Image.Resampling.LANCZOS)
            encoded = _encode(image, has_alpha)
            if encoded is not None:
                return encoded
    except (binascii.Error, OSError, ValueError, Image.DecompressionBombError):
        return None
    return None


def _fit_block(block: dict[str, Any]) -> dict[str, Any]:
    """``block`` within the size limit: shrunk, or a text note when it cannot be."""
    source = block["source"]
    data = source["data"]
    key = hashlib.sha256(data.encode("ascii", "replace")).digest()
    with _cache_lock:
        cached = _cache.get(key)
        if cached is not None:
            _cache.move_to_end(key)
            return cached
    shrunk = _shrink(data)
    megabytes = len(data) / 1024**2
    if shrunk is None:
        logger.warning(
            "Oversized image left out of the request", base64_mb=round(megabytes, 1)
        )
        fitted = {
            "type": "text",
            "text": (
                f"[image omitted: {megabytes:.1f} MB is over the 5 MB limit "
                "and it could not be compressed]"
            ),
        }
    else:
        encoded, media_type = shrunk
        logger.info(
            "Oversized image compressed",
            base64_mb=round(megabytes, 1),
            compressed_bytes=len(encoded),
        )
        fitted = {
            **block,
            "source": {
                **source,
                "media_type": media_type,
                "data": base64.b64encode(encoded).decode("ascii"),
            },
        }
    with _cache_lock:
        _cache[key] = fitted
        while len(_cache) > _CACHE_ENTRIES or _cache_cost() > _CACHE_BYTES:
            _cache.popitem(last=False)
    return fitted


def _cache_cost() -> int:
    return sum(
        len(entry.get("source", {}).get("data", "")) for entry in _cache.values()
    )


def _oversized(block: Any) -> bool:
    if not isinstance(block, dict) or block.get("type") != "image":
        return False
    source = block.get("source")
    if not isinstance(source, dict) or source.get("type") != "base64":
        return False
    data = source.get("data")
    return isinstance(data, str) and len(data) > IMAGE_BASE64_LIMIT


def _fit_content(content: Any) -> Any:
    """``content`` with every oversized image fitted; itself when none is."""
    if not isinstance(content, list):
        return content
    result = []
    changed = False
    for block in content:
        fitted = block
        if _oversized(block):
            fitted = _fit_block(block)
        elif isinstance(block, dict) and block.get("type") == "tool_result":
            nested = _fit_content(block.get("content"))
            if nested is not block.get("content"):
                fitted = {**block, "content": nested}
        changed |= fitted is not block
        result.append(fitted)
    return result if changed else content


def fit_image_bytes(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """``messages`` with every image over the 5 MB limit compressed or left out."""
    result = []
    for msg in messages:
        content = _fit_content(msg.get("content"))
        result.append(
            msg if content is msg.get("content") else {**msg, "content": content}
        )
    return result


def fit_images(
    messages: list[dict[str, Any]], *, extra: int = 0
) -> list[dict[str, Any]]:
    """``messages`` with oversized images resized.

    ``extra`` counts images sent outside ``messages`` (the step's prompt): the
    request-wide limit depends on every image of the step.
    """
    padding = [{"role": "user", "content": [dict(_COUNTED) for _ in range(extra)]}]
    fitted = prepare_anthropic_images([*messages, *(padding if extra else [])])
    return fit_image_bytes(fitted[: len(messages)])
