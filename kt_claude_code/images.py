"""Fit the inline images of a conversation to the API's image limits."""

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
_CACHE_ENTRIES = 4096
_CACHE_BYTES = 128 * 1024**2

# A request with more than 20 images takes none over 2000 px a side. Counted
# along, these hold every image to that from the start, so an image is resized
# once and a running process never holds one a later request refuses.
_COUNTED = {"type": "image", "source": {"type": "url", "url": ""}}
_MANY = {"role": "user", "content": [dict(_COUNTED) for _ in range(21)]}

# What replaces an image, by the digest of its data; ``None`` when nothing has to.
_cache: OrderedDict[bytes, dict[str, Any] | None] = OrderedDict()
_cache_lock = threading.Lock()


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
    """``block`` within both limits; a text note when it cannot be."""
    data = block["source"]["data"]
    key = hashlib.sha256(data.encode("ascii", "replace")).digest()
    with _cache_lock:
        known = key in _cache
        fitted = _cache.get(key)
        if known:
            _cache.move_to_end(key)
    if not known:
        fitted = _fitted(block)
        with _cache_lock:
            _cache[key] = fitted
            while len(_cache) > _CACHE_ENTRIES or _cache_cost() > _CACHE_BYTES:
                _cache.popitem(last=False)
    if fitted is None:
        return block
    return {**block, **fitted} if fitted["type"] == "image" else fitted


def _fitted(block: dict[str, Any]) -> dict[str, Any] | None:
    """What replaces ``block``; ``None`` when it is within the limits as it is."""
    [resized, _] = prepare_anthropic_images(
        [{"role": "user", "content": [block]}, _MANY]
    )
    source = resized["content"][0]["source"]
    if len(source["data"]) <= IMAGE_BASE64_LIMIT:
        if source is block["source"]:
            return None
        return {"type": "image", "source": source}
    megabytes = len(block["source"]["data"]) / 1024**2
    shrunk = _shrink(source["data"])
    if shrunk is None:
        logger.warning(
            "Oversized image left out of the request", base64_mb=round(megabytes, 1)
        )
        note = (
            f"[image omitted: {megabytes:.1f} MB is over the 5 MB limit "
            "and it could not be compressed]"
        )
        return {"type": "text", "text": note}
    encoded, media_type = shrunk
    logger.info(
        "Oversized image compressed",
        base64_mb=round(megabytes, 1),
        compressed_bytes=len(encoded),
    )
    data = base64.b64encode(encoded).decode("ascii")
    return {
        "type": "image",
        "source": {**source, "media_type": media_type, "data": data},
    }


def _cache_cost() -> int:
    return sum(
        len(fitted.get("source", {}).get("data", ""))
        for fitted in _cache.values()
        if fitted is not None
    )


def _inline(block: Any) -> bool:
    if not isinstance(block, dict) or block.get("type") != "image":
        return False
    source = block.get("source")
    return (
        isinstance(source, dict)
        and source.get("type") == "base64"
        and isinstance(source.get("data"), str)
    )


def _fit_content(content: Any) -> Any:
    """``content`` with every inline image fitted; itself when all are."""
    if not isinstance(content, list):
        return content
    result = []
    changed = False
    for block in content:
        fitted = block
        if _inline(block):
            fitted = _fit_block(block)
        elif isinstance(block, dict) and block.get("type") == "tool_result":
            nested = _fit_content(block.get("content"))
            if nested is not block.get("content"):
                fitted = {**block, "content": nested}
        changed |= fitted is not block
        result.append(fitted)
    return result if changed else content


def fit_images(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """``messages`` with every inline image within 2000 px a side and 5 MB.

    The same image always becomes the same bytes, wherever it is sent.
    """
    result = []
    for msg in messages:
        content = _fit_content(msg.get("content"))
        result.append(
            msg if content is msg.get("content") else {**msg, "content": content}
        )
    return result
