"""Long texts of a recorded turn, kept as references to KT's own message.

A turn's entries repeat the message that began it. KT stores that message
already, so its pictures and other long texts are named there by their hash.
"""

import hashlib
from collections.abc import Iterator
from typing import Any

_PREFIX = "kt-ref:"
_LONG_TEXT = 1024


def references(message: Any) -> dict[str, str]:
    """The reference of each long text in ``message``."""
    return {
        text: _PREFIX
        + hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()
        for text in _texts(message)
        if len(text) > _LONG_TEXT
    }


def replace(value: Any, names: dict[str, str]) -> Any:
    """``value`` with each text that ``names`` lists replaced, the rest as it is."""
    if not names:
        return value
    if isinstance(value, str):
        return names.get(value, value)
    if isinstance(value, dict):
        return {key: replace(item, names) for key, item in value.items()}
    if isinstance(value, list):
        return [replace(item, names) for item in value]
    return value


def _texts(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, (dict, list)):
        for item in value.values() if isinstance(value, dict) else value:
            yield from _texts(item)
