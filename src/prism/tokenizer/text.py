"""Turn an item's metadata into the text the content encoder reads."""

from __future__ import annotations

import html
import re
from collections.abc import Mapping
from typing import Any

_TAG = re.compile(r"<[^>]+>")
_SPACE = re.compile(r"\s+")


def _clean(value: object) -> str:
    text = html.unescape(str(value))
    return _SPACE.sub(" ", _TAG.sub(" ", text)).strip()


def _categories(value: object) -> str:
    """Amazon gives a list of category paths; use the first path, most general first."""
    if isinstance(value, list) and value:
        first = value[0]
        if isinstance(first, list):
            return " > ".join(_clean(c) for c in first if c)
        return " > ".join(_clean(c) for c in value if c)
    return _clean(value) if value else ""


def item_text(item: Mapping[str, Any]) -> str:
    """Title, brand, category path and description, skipping fields that are missing.

    Price is left out: the tokenizer is meant to place items by what they are, and the same item
    at a different price should get the same code. The encoder truncates long descriptions.
    """
    parts = []
    for label, value in (
        ("Title", _clean(item.get("title") or "")),
        ("Brand", _clean(item.get("brand") or "")),
        ("Category", _categories(item.get("categories"))),
        ("Description", _clean(item.get("description") or "")),
    ):
        if value:
            parts.append(f"{label}: {value}")
    return "; ".join(parts)
