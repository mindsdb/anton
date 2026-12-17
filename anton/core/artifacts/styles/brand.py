"""The org brand a host sends with a turn (ENG-5738), read defensively.

The same shape on the cloud turn request (`TurnRequestV1.brand`) and on
`ChatSessionConfig.brand`; every key is optional:

    {"name", "accent", "background_light", "background_dark", "font": "standard"|"mono",
     "radius", "logo_data_uri", "guidelines", "house_style", "allowed_styles"}

A key of the wrong type or value is dropped, never the whole brand: a host's
mistake in one field must not lose the rest.
"""

from __future__ import annotations

import base64
import binascii
import re

from . import catalog

LOGO_MAX_BYTES = 200 * 1024
GUIDELINES_MAX_CHARS = 2000
_HEX = re.compile(r"#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{6})")
_LOGO = re.compile(r"data:image/(png|jpeg|webp|svg\+xml);base64,([A-Za-z0-9+/=\s]+)")
LOGO_SUFFIX = {"png": ".png", "jpeg": ".jpg", "webp": ".webp", "svg+xml": ".svg"}


def _hex(value: object) -> str | None:
    if not isinstance(value, str) or not _HEX.fullmatch(value.strip()):
        return None
    h = value.strip().lower()
    return "#" + "".join(c * 2 for c in h[1:]) if len(h) == 4 else h


def logo_bytes(uri: str) -> tuple[str, bytes] | None:
    """(file suffix, bytes) of a `data:image/...;base64,` logo, or None."""
    m = _LOGO.fullmatch(uri.strip()) if isinstance(uri, str) else None
    if m is None:
        return None
    try:
        data = base64.b64decode(re.sub(r"\s+", "", m.group(2)), validate=True)
    except (binascii.Error, ValueError):
        return None
    if not data or len(data) > LOGO_MAX_BYTES:
        return None
    return LOGO_SUFFIX[m.group(1)], data


def parse_brand(raw: object) -> dict | None:
    """The brand's valid keys, or None when there is no brand (absent, not an object, or nothing valid)."""
    if not isinstance(raw, dict):
        return None
    out: dict = {}
    name = raw.get("name")
    if isinstance(name, str) and name.strip():
        out["name"] = name.strip()[:120]
    for key in ("accent", "background_light", "background_dark"):
        colour = _hex(raw.get(key))
        if colour:
            out[key] = colour
    if raw.get("font") in ("standard", "mono"):
        out["font"] = raw["font"]
    radius = raw.get("radius")
    if isinstance(radius, (int, float)) and not isinstance(radius, bool) and 0 <= radius <= 64:
        out["radius"] = int(radius)
    logo = raw.get("logo_data_uri")
    if isinstance(logo, str) and logo_bytes(logo) is not None:
        out["logo_data_uri"] = logo.strip()
    guidelines = raw.get("guidelines")
    if isinstance(guidelines, str) and guidelines.strip():
        out["guidelines"] = guidelines.strip()[:GUIDELINES_MAX_CHARS]
    if catalog.is_slug(raw.get("house_style")):
        out["house_style"] = raw["house_style"]
    allowed = raw.get("allowed_styles")
    if isinstance(allowed, list):
        kept = list(dict.fromkeys(s for s in allowed if catalog.is_slug(s)))
        if kept:
            out["allowed_styles"] = kept
    return out or None


def allowed_styles(brand: dict | None) -> list[str]:
    """The org's allowed styles; [] when every style is allowed."""
    return list((brand or {}).get("allowed_styles") or [])


def house_style(brand: dict | None) -> str | None:
    """The org's house style when it may be used (inside its own allowed list)."""
    slug = (brand or {}).get("house_style")
    allowed = allowed_styles(brand)
    return slug if slug and (not allowed or slug in allowed) else None


__all__ = ["GUIDELINES_MAX_CHARS", "LOGO_MAX_BYTES", "allowed_styles", "house_style", "logo_bytes", "parse_brand"]
