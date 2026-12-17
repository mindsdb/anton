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


def credits() -> str:
    return _data()["credits"]


@lru_cache(maxsize=1)
def _name_pattern() -> re.Pattern[str]:
    names = sorted({s["name"] for s in _data()["styles"]} | set(_by_slug()), key=len, reverse=True)
    name = "(?:the )?(" + "|".join(re.escape(n) for n in names) + r")"
    # Asked for as a style, not a word in passing: "a flat price" names no style.
    return re.compile(
        rf"(?<![\w-])(?:{name}(?= (?:style|look|theme)\b)"
        rf"|(?:make (?:it|this|the \w+)|restyle(?: it| this)?(?: as| in| to| into)?|switch(?: it)? to"
        rf"|change (?:it|the style|the look) to|in) {name}(?![\w-]))",
        re.I,
    )


def named_in(text: str | None) -> str | None:
    """The slug of a style the text asks for by its shown name or slug ("make it Bauhaus",
    "in the Swiss style"), or None."""
    m = _name_pattern().search(text or "")
    if m is None:
        return None
    found = (m.group(1) or m.group(2)).lower()
    return next((s["slug"] for s in _data()["styles"] if found in (s["slug"], s["name"].lower())), None)


# The deck palettes and type pairings the generator offered before the
# catalog (ENG-5126), by name, to the style nearest each: cowork's
# `presentations` skill still has the agent name them. A palette wins over a
# pairing named with it.
LEGACY_LOOKS = {
    "sheet and biro": "swiss", "paper and vermilion": "modernist-book", "frost and slate": "clinical-futurism",
    "blush and plum": "typographic-maximalism", "stone and blueprint": "technical-manual",
    "oxblood and grey": "new-wave", "charcoal and sage": "instrumentation", "forest and brass": "art-deco",
    "midnight and coral": "digital-maximalism", "ink and acid": "cyberpunk", "graphite and orange": "dark-industrial",
}
LEGACY_PAIRINGS = {
    "editorial": "editorial", "classic": "academic", "modern": "flat", "fashion": "luxury-editorial",
    "swiss": "swiss", "geometric": "bauhaus", "slab": "olivetti", "technical": "technical-manual",
    "bold": "constructivism",
}
_LEGACY_LOOK = re.compile(r"\b(" + "|".join(LEGACY_LOOKS) + r")\b", re.I)
_LEGACY_PAIRING = re.compile(r"\b(" + "|".join(LEGACY_PAIRINGS) + r") (?:type )?pairing\b", re.I)


def legacy_look(text: str | None) -> str | None:
    """The style for an old deck palette or pairing the text names ("the Sheet and
    biro palette", "Editorial pairing"), or None."""
    m = _LEGACY_LOOK.search(text or "")
    if m:
        return LEGACY_LOOKS[m.group(1).lower()]
    m = _LEGACY_PAIRING.search(text or "")
    return LEGACY_PAIRINGS[m.group(1).lower()] if m else None


def requested_in(text: str | None) -> str | None:
    """The style the text asks for: by name, or by an old deck palette or pairing."""
    return named_in(text) or legacy_look(text)


__all__ = ["LEGACY_LOOKS", "LEGACY_PAIRINGS", "credits", "get", "is_slug", "legacy_look", "named_in",
           "requested_in", "slugs", "summary"]
