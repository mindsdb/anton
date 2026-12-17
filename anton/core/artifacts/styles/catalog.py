"""The 85 styles as data, read from `catalog.json` once.

Importable by hosts (cowork-server lists the styles for its UI): json and
the standard library only, beyond the parent `anton.core.artifacts` package
(pydantic models), which the import loads.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

_PATH = Path(__file__).with_name("catalog.json")


@lru_cache(maxsize=1)
def _data() -> dict:
    return json.loads(_PATH.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def _by_slug() -> dict[str, dict]:
    return {s["slug"]: s for s in _data()["styles"]}


def slugs() -> list[str]:
    """Every style's slug, in the catalog's stable order."""
    return list(_by_slug())


def is_slug(value: object) -> bool:
    return isinstance(value, str) and value in _by_slug()


def get(slug: str) -> dict | None:
    """The style's record, or None for an unknown slug."""
    return _by_slug().get(slug) if isinstance(slug, str) else None


def summary() -> list[dict]:
    """What a UI lists: slug, shown name, family, tier, page kinds and the one-line description."""
    return [
        {"slug": s["slug"], "name": s["name"], "family": s["family"], "tier": s["tier"],
         "page_kinds": list(s["page_kinds"]), "one_line": s["one_line"]}
        for s in _data()["styles"]
    ]


def page_kinds() -> dict[str, dict[str, list[str]]]:
    """Per page kind, the styles to start from: `first` choices, then the
    `expressive` ones, which lead when the request has energy."""
    return _data()["page_kinds"]


@lru_cache(maxsize=1)
def _name_pattern() -> re.Pattern[str]:
    names = sorted({s["name"] for s in _data()["styles"]}, key=len, reverse=True)
    name = "(?:the )?(" + "|".join(re.escape(n) for n in names) + r")"
    # Asked for as a style, by its shown name, never a slug or a word in
    # passing: "in her report" or "a flat price" names no style.
    return re.compile(
        rf"(?<![\w-])(?:{name}(?= (?:style|look|theme)\b)"
        rf"|(?:make (?:it|this|the \w+)|restyle(?: it| this)?(?: as| in| to| into)?|switch(?: it)? to) {name}(?![\w-]))",
        re.I,
    )


def named_in(text: str | None) -> str | None:
    """The slug of a style the text asks for by its shown name ("make it Bauhaus",
    "in the Swiss style"), or None."""
    m = _name_pattern().search(text or "")
    if m is None:
        return None
    found = (m.group(1) or m.group(2)).lower()
    return next((s["slug"] for s in _data()["styles"] if s["name"].lower() == found), None)


def requested_style(tc_input: dict) -> tuple[str, str]:
    """(the slug a tool call's `style` names, or ""; an error for an unknown one, or "")."""
    raw = tc_input.get("style")
    if not isinstance(raw, str) or not raw.strip():
        return "", ""
    slug = raw.strip().lower()
    if is_slug(slug):
        return slug, ""
    return "", (f"Error: `{raw.strip()[:80]}` is not a catalog style. Pass a slug from the style cards "
                "(`show_style_options`), or omit `style`.")


__all__ = ["get", "is_slug", "named_in", "page_kinds", "requested_style", "slugs", "summary"]
