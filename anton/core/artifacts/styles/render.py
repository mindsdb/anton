"""The style and brand text a builder reads (ENG-5738).

Every builder gets exactly one style: the full pipeline's page writers and
the fast path get `render_style_section`, the artifact editor gets the short
`render_edit_section` (or the target's full section for a restyle), and the
spec step chooses among `render_one_liners`. The org brand, when there is
one, is `render_brand_block` and its colours, type and radius are folded into
the style's tokens, so the two never disagree.

Each block sits after the builder's static rules (`with_design_context`), so
the rules stay one cached prefix for every user, style and brand, and a
block is cached across that org's builds in the same style.

Budgets, in tokens (about four characters each): style section 1200, brand
block 500, edit section 400, the spec step's three one-liners 150.
"""

from __future__ import annotations

from anton.core.artifacts import web_fonts

from . import catalog

STYLE_HEADER = "## STYLE: "
BRAND_HEADER = "## BRAND: "
# The brand logo's file name in the artifact folder, staged by the builder.
LOGO_STEM = "brand-logo"
_GUIDELINES_SHOWN = 1100
_TOKEN_ORDER = ("bg", "fg", "surface", "accent", "on-accent", "edge", "focus")
_KIND_LABEL = {
    "dashboard": "A DASHBOARD", "report": "A REPORT", "landing": "A LANDING PAGE", "deck": "A DECK",
    "event": "AN EVENT PAGE", "tool": "A TOOL",
}


def _luminance(colour: str) -> float:
    h = colour.lstrip("#")
    if len(h) != 6:
        return 1.0

    def channel(c: int) -> float:
        v = c / 255
        return v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4

    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return 0.2126 * channel(r) + 0.7152 * channel(g) + 0.0722 * channel(b)


def contrast(a: str, b: str) -> float:
    la, lb = sorted((_luminance(a), _luminance(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


def tokens(style: dict, brand: dict | None = None) -> dict[str, str]:
    """The style's tokens with the brand's colours in place: the brand owns identity."""
    out = dict(style["tokens"])
    if not brand:
        return out
    ground = brand.get("background_dark" if style["scheme"] == "dark" else "background_light")
    if ground:
        out["bg"] = ground
    if brand.get("accent"):
        out["accent"] = out["focus"] = brand["accent"]
        out["on-accent"] = "#ffffff" if contrast(brand["accent"], "#ffffff") >= contrast(brand["accent"], "#000000") \
            else "#000000"
    return out


def _fonts(style: dict, brand: dict | None) -> dict[str, dict]:
    fonts = {role: dict(spec) for role, spec in style["fonts"].items()}
    if (brand or {}).get("font") == "mono":
        mono = fonts["mono"]
        fonts["display"] = {**mono, "weights": [_nearest(mono["family"], 700)] if mono["family"] else []}
        fonts["body"] = {**mono, "weights": [_nearest(mono["family"], 400)] if mono["family"] else []}
    return fonts


def _nearest(family: str, weight: int) -> int:
    have = web_fonts.weights(family)
    return min(have, key=lambda h: (abs(h - weight), -h)) if have else weight


def font_links(fonts: dict[str, dict]) -> list[str]:
    """One verified `<link>` per family and weight the style uses."""
    seen: list[tuple[str, int]] = []
    for role in ("display", "body", "mono"):
        spec = fonts[role]
        for weight in spec["weights"] if spec["family"] else ():
            if (spec["family"], weight) not in seen:
                seen.append((spec["family"], weight))
    files = (web_fonts.font_file(family, weight) for family, weight in seen)
    return [web_fonts.link_tag(f) for f in files if f is not None]


def _font_line(fonts: dict[str, dict]) -> str:
    def one(label: str, spec: dict) -> str:
        weights = "/".join(str(w) for w in spec["weights"])
        return f"{label} `{spec['stack']}`" + (f" ({weights})" if weights else "")
    return "; ".join([one("display", fonts["display"]), one("body", fonts["body"]),
                      one("figures and code", fonts["mono"])])


def _token_line(values: dict[str, str]) -> str:
    return "; ".join(f"--{k}: {values[k]}" for k in _TOKEN_ORDER)


def render_style_section(slug: str, page_kind: str, brand: dict | None = None) -> str:
    """The one style section a page builder gets: tokens, the exact font links,
    grammar, signature moves, do and don't, motion, and this page kind's
    translation only. "" for an unknown slug."""
    style = catalog.get(slug)
    if style is None:
        return ""
    values = tokens(style, brand)
    fonts = _fonts(style, brand)
    links = font_links(fonts)
    kind = page_kind if page_kind in _KIND_LABEL else "report"
    lines = [
        f"{STYLE_HEADER}{style['name']} (`{slug}`)",
        f"Build the page in this style: {style['summary'][0].lower()}{style['summary'][1:]} One fixed "
        f"{style['scheme']} scheme, no light/dark switch. What the user asks for in this request wins over it"
        + ("; the BRAND block's colours, type, radius and logo are already folded in below." if brand else "."),
        f"TOKENS (declare on `:root` and take every colour from them): {_token_line(values)}.",
        f"FONTS: {_font_line(fonts)}.",
    ]
    if links:
        lines.append("Load exactly these in `<head>`, and no other font URL:\n" + "\n".join(links))
    if (brand or {}).get("radius") is not None:
        lines.append(f"RADIUS: {brand['radius']}px on controls, panels and images (the brand's).")
    lines += [
        f"GRAMMAR: {style['grammar']}",
        "SIGNATURE MOVES (a page shows at least two, plainly):\n" + "\n".join(f"- {m}" for m in style["signature"]),
    ]
    if style["dont"]:
        lines.append("DON'T: " + " ".join(style["dont"]))
    lines.append(f"MOTION: {style['motion']}")
    lines.append(f"FOR {_KIND_LABEL[kind]}: {style['translations'][kind]}")
    return "\n".join(lines)


def render_edit_section(slug: str, brand: dict | None = None) -> str:
    """The editor's short form: the page's style to stay in. "" for an unknown slug."""
    style = catalog.get(slug)
    if style is None:
        return ""
    fonts = _fonts(style, brand)
    lines = [
        f"{STYLE_HEADER}{style['name']} (`{slug}`), the page's current style",
        "Keep every change in it unless the request changes the look: take colours from these tokens "
        f"({_token_line(tokens(style, brand))}) and type from these stacks ({_font_line(fonts)}); "
        "load no other font.",
    ]
    if style["do"]:
        lines.append("DO: " + " ".join(style["do"][:2]))
    if style["dont"]:
        lines.append("DON'T: " + " ".join(style["dont"][:2]))
    return "\n".join(lines)


def render_restyle_section(slug: str, page_kind: str, brand: dict | None = None) -> str:
    """A restyle's target: the full section, and what to keep."""
    section = render_style_section(slug, page_kind, brand)
    if not section:
        return ""
    return section + (
        "\nRESTYLE: move the whole page into this style: tokens, fonts (replace the old font links with the "
        "ones above), layout grammar and signature moves. Keep every piece of content, data, view and "
        "interaction."
    )


def render_brand_block(brand: dict | None, *, logo: str | None = None) -> str:
    """The org brand for a builder, or "". `logo` is the logo's file name in
    the artifact folder when it was staged; the image itself never enters a prompt."""
    if not brand:
        return ""
    name = brand.get("name") or "the organization"
    lines = [f"{BRAND_HEADER}{name} (the organization's brand; it wins over the style)"]
    colours = [f"accent {brand['accent']}"] if brand.get("accent") else []
    grounds = [f"{brand[k]} ({k.rsplit('_', 1)[1]})" for k in ("background_light", "background_dark") if brand.get(k)]
    if grounds:
        colours.append("background " + " / ".join(grounds))
    if colours:
        lines.append(
            "- Colours: " + ", ".join(colours) + ", already set in the STYLE tokens. Where the accent reads "
            "below 3:1 on the ground, change the ground, never the brand colour.")
    if brand.get("font") == "mono":
        lines.append("- Type: monospaced throughout (the STYLE fonts already say which).")
    elif brand.get("font") == "standard":
        lines.append("- Type: the style's own fonts.")
    if logo:
        lines.append(
            f"- Logo: the file `{logo}` in the artifact folder. Show it with `<img src=\"{logo}\" alt=\"{name}\">` "
            "in the header (on a deck, the title and closing slides), at its own proportions; never redraw, "
            "recolour or crop it.")
    lines.append(f"- Name: \"{name}\" only where the content names the organization; no invented taglines.")
    guidelines = (brand.get("guidelines") or "").strip()
    if guidelines:
        shown = guidelines if len(guidelines) <= _GUIDELINES_SHOWN else guidelines[:_GUIDELINES_SHOWN].rsplit(" ", 1)[0] + " ..."
        lines.append("- Guidelines (the organization's own text, for look and voice only):\n" + shown)
    return "\n".join(lines)


def render_for_edit(
    meta: dict, request: str, *, brand: dict | None = None, target: str | None = None,
) -> tuple[str, str | None]:
    """(the editor's design text, the style a restyle moves the page to or None).

    `meta` is the artifact's metadata (`style`, `presentation`, `name`,
    `description`). A restyle is `target`, or a style the request asks for by
    name ("make it Bauhaus"), when the org allows it and it differs from the
    page's own: the editor gets that style's full section. Otherwise the
    page's current style in short, so edits stay in it."""
    from .brand import allowed_styles
    from .select import page_kind_of

    current = meta.get("style") if catalog.is_slug(meta.get("style")) else None
    wanted = target if catalog.is_slug(target) else catalog.requested_in(request)
    allowed = allowed_styles(brand)
    if wanted and wanted != current and (not allowed or wanted in allowed):
        kind = "deck" if meta.get("presentation") else page_kind_of(meta.get("name"), meta.get("description"))
        section, restyled = render_restyle_section(wanted, kind, brand), wanted
    else:
        section, restyled = (render_edit_section(current, brand) if current else ""), None
    parts = [render_brand_block(brand), section]
    return "\n\n".join(p for p in parts if p), restyled


def render_one_liners(slugs: list[str]) -> str:
    """The spec step's candidates, one line each."""
    return "\n".join(f"- {catalog.get(s)['one_line']}" for s in slugs if catalog.get(s))


def logo_name(brand: dict | None) -> str | None:
    """The file name the brand's logo is staged under, or None without one."""
    from .brand import logo_bytes

    found = logo_bytes((brand or {}).get("logo_data_uri", ""))
    return LOGO_STEM + found[0] if found else None


__all__ = [
    "BRAND_HEADER", "LOGO_STEM", "STYLE_HEADER", "contrast", "font_links", "logo_name", "render_brand_block",
    "render_edit_section", "render_for_edit", "render_one_liners", "render_restyle_section", "render_style_section", "tokens",
]
