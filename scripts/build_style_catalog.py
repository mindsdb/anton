"""Build the artifact style catalog (ENG-5738) from the source guides.

From the repository root:

  python scripts/build_style_catalog.py
  uv run --no-project --with fonttools --with brotli python scripts/build_style_catalog.py --card-fonts
  uv run --no-project --with playwright --with pillow python scripts/build_style_catalog.py --previews
  uv run --no-project --with pillow python scripts/build_style_catalog.py --thumbs

Downloads the 85 guides of the interfaces collection
(https://interfaces.apps.jbl2024.com, MIT) as `docs/styles/<slug>.md`, and the
site's stylesheets `assets/{specimen,studies,refinements}.css`, whose
`.<slug>{--bg:..}` rules carry each style's tokens, into `.cache/style-catalog/`
(gitignored; delete it to fetch again). Fonts come from the committed
`anton/core/artifacts/styles/fonts.json`: Fontsource packages on jsDelivr at
exact versions, with sha384 SRI per file.

Writes, under anton/core/artifacts/styles/:
- catalog.json: one record per style plus the page-kind table and the
  credits, the only form the code reads;
- fonts.json: trimmed to the weights the catalog loads (and the weights a
  brand that asks for monospaced type loads);
- with --card-fonts, card_fonts/<family>-<weight>.woff2: each display face
  cut to basic Latin with pyftsubset, from the verified woff2 (its SRI is
  checked first), and card_fonts/<family>-<weight>-name.woff2: each body
  face cut to the letters of its own name, for the style cards, which make
  no network request;
- with --previews, card_previews/<app>-<slug>.webp: the top of each style's
  showroom page (`pulse`, a dashboard, and `daily`, a newspaper) at
  1280x800, shrunk to 560 px wide, captured with Playwright in the installed
  Chrome (`channel="chrome"`), the showroom's own navigation and labels hidden,
  its kickers dropped and the source names of renamed styles rewritten to
  the catalog's names (the build fails if one is left in the page's text);
- with --thumbs, card_thumbs/<app>-<slug>.webp: each preview at 240 px wide,
  for the cards' browser of every style.

The source names of styles named after products, companies, people or films
stay only in the credits; every text the code shows is scrubbed of them.
"""

from __future__ import annotations

import base64
import hashlib
import json
import re
import shutil
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "anton/core/artifacts/styles"
CACHE_DIR = ROOT / ".cache/style-catalog"
FONTS_PATH = OUT_DIR / "fonts.json"
STYLESHEETS = ("specimen", "studies", "refinements")

SOURCE = "https://interfaces.apps.jbl2024.com"

# Shown names for styles named after a product, company, person or film.
RENAMES = {
    "windows95": "Teal Desktop", "windows31": "Grey Bureau", "macintosh": "One-Bit", "aqua": "Liquid Gel",
    "amiga": "Blitter Blue", "os2": "Folder Kingdom", "nextstep": "Graphite Cube", "palm": "Stylus Green",
    "atari-st": "Stipple Desk", "xerox-star": "Document Desk", "msdos": "Blue Prompt", "borland": "Text Windows",
    "hypercard": "Card Stack", "unix-workstation": "Lab Workstation", "lcars": "Bridge Console",
    "nosedive": "Five-Star Pastel", "her": "Tender Machine", "retro": "Teletext Salon",
    "frutiger-aero": "Skyglass", "braun": "Quiet Appliance", "olivetti": "Typewriter Modern",
    "material": "Layered Paper",
}
# What a renamed style looks like, in the catalog's own words: its summary.
LOOKS = {
    "windows95": "Teal ground, grey bevels, navy title bars.",
    "windows31": "Program groups and framed grey windows.",
    "macintosh": "Monochrome desktop and pixel icons.",
    "aqua": "Glossy gel controls and pinstripe translucency.",
    "amiga": "Blue screen, white stripes, orange selection.",
    "os2": "Object desktop, folders and workplace views.",
    "nextstep": "Grayscale bevels and inspectors.",
    "palm": "Small green-grey screens and simple forms.",
    "atari-st": "Stippled green desktop and patterned title strips.",
    "xerox-star": "The first document-centred desktop.",
    "msdos": "Character cells on deep blue.",
    "borland": "Character windows and command strips.",
    "hypercard": "Linked cards and stack navigation.",
    "unix-workstation": "Dense technical workstation-era workspaces.",
    "lcars": "Continuous coloured bars and labelled zones.",
    "nosedive": "Matte pastels and circular framing.",
    "her": "Warm vermilion framing and soft type.",
    "retro": "Ivory housing and an amber character display.",
    "frutiger-aero": "Glossy optimism, sky and water imagery.",
    "braun": "Pale housing, recessed displays, paired keys.",
    "olivetti": "Italian office-machine humanism.",
    "material": "Layered surfaces and explicit component roles.",
}
# Shorter shown names where the source title carries a subtitle.
SHORT_NAMES = {
    "academic": "Academic", "institutional-modernism": "Institutional Modernism", "swiss": "Swiss", "ulm": "Ulm",
    "isotype": "ISOTYPE", "bento": "Bento", "flat": "Flat", "memphis": "Memphis", "instrumentation": "Instrumentation",
    "japanese-minimalism": "Japanese Minimalism", "high-tech": "High-Tech", "modernist-book": "Modernist Book",
    "monochrome": "Monochrome", "cartographic": "Cartographic", "new-wave": "New Wave", "y2k": "Y2K",
    "space-age": "Space Age", "early-web": "Early Web", "terminal": "Terminal",
}

# Any sentence naming one of these is dropped from shown text (after the
# source names of renamed styles are replaced by their new names).
BANNED = re.compile(
    r"\b(?:Windows|Microsoft|Macintosh|Mac OS|Apple|Aqua|Amiga|Workbench|Commodore|OS/2|Warp|NeXT\w*|Palm|"
    r"Atari|GEM|Xerox|MS-DOS|DOS|Borland|Turbo|HyperCard|LCARS|Star Trek|Nosedive|Black Mirror|Her|"
    r"Spike Jonze|Jonze|Giscard\w*|Minitel|Frutiger|Braun|Rams|Olivetti|Material Design|Google|Android|"
    r"Unix|UNIX|X11|Motif|Sun|SGI|IRIX|film|episode|Netflix|Bauhaus-Archiv|Vitra)\b"
)
# Sentences about the source site's own apparatus, not the style.
APPARATUS = re.compile(
    r"fixture|specimen|showroom|laboratory|emulat|reconstruction|supplied|monograph|study|studies|"
    r"Design System|publication shell|\.html|\.css|\.js\b|task contract|the collection|Nearest contrast|"
    r"native reading|software translation",
    re.I,
)

# The ticket's catalog table: tier, expressive, what each style is best for.
A, E, Q = "auto", "expressive", "asked"
TABLE: dict[str, tuple[str, str]] = {
    "swiss": (A, "dashboard, deck, report, landing"), "editorial": (A, "report, deck, newsletter"),
    "brutal": (E, "landing, deck, creative tools"), "bauhaus": (A, "deck, poster, landing"),
    "de-stijl": (E, "deck, poster"), "art-deco": (E, "event, luxury, deck"), "ulm": (A, "deck, wayfinding, report"),
    "constructivism": (E, "deck, poster, campaign"), "new-wave": (E, "poster, creative deck"),
    "deconstructivism": (E, "creative, portfolio"), "braun": (A, "tool, product page"),
    "olivetti": (A, "tool, product, report"), "high-tech": (E, "ops dashboard, engineering"),
    "architectural-brutalism": (E, "architecture, portfolio"), "instrumentation": (A, "ops dashboard, monitoring"),
    "japanese-minimalism": (A, "tool, wellness, product"), "memphis": (E, "event, kids, consumer"),
    "skeuo": (Q, ""), "technical-manual": (A, "docs, how-to, runbook"),
    "isotype": (A, "quantities, explainer, deck"), "academic": (A, "research, paper"),
    "luxury-editorial": (A, "luxury, brand deck, landing"), "modernist-book": (A, "long report, essay"),
    "archival-design": (A, "archive, history, catalog"), "typographic-maximalism": (E, "landing, manifesto deck"),
    "arts-crafts": (E, "food, craft, event"), "letterpress": (E, "invitation, menu, poster"),
    "scientific-publishing": (A, "research, analysis"), "cartographic": (A, "maps, geo reports"),
    "punk-zine": (E, "poster, music, zine"), "web-brutalism": (Q, ""), "flat": (A, "landing, tool"),
    "material": (A, "tool, app"), "glass": (E, "landing over imagery"), "neumorphism": (E, "tool, widget"),
    "clay": (E, "kids, consumer landing"), "radical-minimalism": (A, "portfolio, simple tool"),
    "monochrome": (A, "dashboard, docs"), "bento": (A, "landing, dashboard"),
    "corporate-memphis": (E, "SaaS landing, onboarding"), "digital-maximalism": (E, "launch, music, gaming"),
    "soft-ui": (A, "tool, wellness"), "dark-industrial": (A, "ops dashboard"), "anti-design": (E, "creative, poster"),
    "cassette": (Q, ""), "space-age": (E, "launch, science outreach"), "corporate-dystopian": (Q, ""),
    "cyberpunk": (E, "security, gaming"), "solarpunk": (E, "climate, energy, ESG"), "lcars": (Q, ""),
    "atompunk": (Q, ""), "clinical-futurism": (A, "health, lab dashboard"), "nosedive": (Q, ""), "her": (Q, ""),
    "retro": (Q, ""), "terminal": (Q, ""), "xerox-star": (Q, ""), "macintosh": (Q, ""), "nextstep": (Q, ""),
    "unix-workstation": (Q, ""), "early-web": (Q, ""), "frutiger-aero": (E, "consumer, nostalgic landing"),
    "y2k": (E, "launch, fashion, music"), "windows95": (Q, ""), "amiga": (Q, ""), "os2": (Q, ""), "aqua": (Q, ""),
    "msdos": (Q, ""), "palm": (Q, ""), "hypercard": (Q, ""), "borland": (Q, ""), "atari-st": (Q, ""),
    "windows31": (Q, ""), "institutional-modernism": (A, "government, public report"),
    "scientific-rationalism": (A, "metrics, lab report"), "paper-computing": (A, "notes, documents"),
    "quiet-computing": (A, "health, accessibility, calm tools"), "mechanical-digitalism": (E, "ops, hardware"),
    "archival-computing": (A, "records, catalog"), "domestic-futurism": (E, "consumer product, home"),
    "typographic-computing": (E, "essay, manifesto"), "civic-futurism": (A, "civic, public data"),
    "post-dashboard": (A, "executive dashboard, briefing"), "technical-romanticism": (E, "engineering story, deck"),
    "spatial-computing": (E, "maps, planning, explainer"),
}

PAGE_KINDS = ("dashboard", "report", "landing", "deck", "event", "tool")
# Words of "best for" that put a style under a page kind.
KIND_WORDS = {
    "dashboard": ("dashboard", "ops", "monitoring", "metrics"),
    "report": ("report", "docs", "research", "paper", "essay", "analysis", "briefing", "how-to", "runbook",
               "notes", "documents", "records", "catalog", "archive", "history", "newsletter", "explainer"),
    "landing": ("landing", "product", "launch", "portfolio", "onboarding", "consumer"),
    "deck": ("deck",),
    "event": ("event", "poster", "invitation", "menu", "campaign", "music", "zine", "creative"),
    "tool": ("tool", "app", "widget"),
}
# Subjects and the words of "best for" that tag them; the ticket's subject
# table is folded in through SUBJECT_FIRST.
SUBJECT_WORDS = {
    "finance": (), "health": ("health", "wellness", "accessibility"), "climate": ("climate", "energy", "esg"),
    "kids": ("kids",), "consumer": ("consumer", "home"), "luxury": ("luxury", "fashion"),
    "engineering": ("engineering", "hardware", "runbook"), "government": ("government", "civic", "public"),
    "research": ("research", "paper", "lab", "science"), "maps": ("maps", "geo", "planning", "wayfinding"),
    "quantities": ("quantities",), "security": ("security",), "gaming": ("gaming",), "music": ("music",),
    "food": ("food", "menu"), "architecture": ("architecture",), "history": ("history", "archive", "records"),
}
SUBJECT_FIRST = {
    "finance": ["swiss", "editorial"], "health": ["quiet-computing", "clinical-futurism"], "climate": ["solarpunk"],
    "kids": ["clay", "memphis"], "consumer": ["clay", "memphis"], "luxury": ["luxury-editorial", "art-deco"],
    "engineering": ["technical-manual", "high-tech"], "government": ["institutional-modernism", "civic-futurism"],
    "research": ["scientific-publishing", "academic"], "maps": ["cartographic"], "quantities": ["isotype"],
}
# The ticket's page-kind table: first choices, then the expressive ones.
KIND_TABLE = {
    "dashboard": (["dark-industrial", "instrumentation", "swiss", "bento", "post-dashboard", "monochrome",
                   "scientific-rationalism"], ["high-tech", "mechanical-digitalism", "clinical-futurism", "cyberpunk"]),
    "report": (["editorial", "modernist-book", "scientific-publishing", "technical-manual",
                "institutional-modernism", "quiet-computing"],
               ["luxury-editorial", "archival-design", "cartographic", "isotype", "academic"]),
    "landing": (["bento", "swiss", "flat", "soft-ui", "glass", "luxury-editorial"],
                ["brutal", "clay", "y2k", "frutiger-aero", "digital-maximalism", "typographic-maximalism",
                 "space-age", "solarpunk"]),
    "deck": (["swiss", "editorial", "luxury-editorial", "ulm", "bauhaus", "isotype"],
             ["de-stijl", "constructivism", "new-wave", "art-deco", "memphis", "brutal", "typographic-maximalism"]),
    "event": (["memphis", "art-deco", "letterpress", "bauhaus"],
              ["punk-zine", "new-wave", "constructivism", "deconstructivism", "anti-design", "arts-crafts"]),
    "tool": (["material", "flat", "soft-ui", "braun", "olivetti", "japanese-minimalism"],
             ["neumorphism", "domestic-futurism", "spatial-computing"]),
}

# Fonts for the guides whose tokens name none, from their Typography sections.
FONT_OVERRIDES = {
    "her": ("'Lato', 'Avenir Next', 'Helvetica Neue', Arial, sans-serif",) * 2,
    "nosedive": ("'Helvetica Neue', 'Clear Sans', Arial, sans-serif",) * 2,
}
SYSTEM_MONO = "ui-monospace, Menlo, Consolas, monospace"
TOKEN_KEYS = ("bg", "fg", "surface", "accent", "on-accent", "edge", "focus")


# ── text ─────────────────────────────────────────────────────────────────


def _plain(text: str) -> str:
    text = re.sub(r"`([^`]*)`", r"\1", text)
    text = re.sub(r"\*\*([^*]*)\*\*|\*([^*]*)\*", lambda m: m.group(1) or m.group(2), text)
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
    return re.sub(r"\s+", " ", text).strip()


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", _plain(text)) if s.strip()]


def _renamed(text: str, slug: str, source_name: str) -> str:
    if slug in RENAMES:
        for name in {source_name, source_name.split(" (")[0]}:
            text = text.replace(name, RENAMES[slug])
    return text


def _clean(text: str, slug: str, source_name: str, *, limit: int = 0) -> str:
    """Shown text: renamed, without banned names or the site's apparatus, at most `limit` chars."""
    kept: list[str] = []
    for sentence in _sentences(_renamed(text, slug, source_name)):
        if BANNED.search(sentence) or APPARATUS.search(sentence):
            continue
        if limit and len(" ".join([*kept, sentence])) > limit:
            break
        kept.append(sentence)
    return " ".join(kept)


def _section(md: str, title: str) -> str:
    m = re.search(rf"^## {re.escape(title)}\s*\n(.*?)(?=^## |\Z)", md, re.S | re.M)
    return m.group(1).strip() if m else ""


def _parse_md(md: str) -> dict:
    """The guide's token table, family and Visual DNA scores."""
    tokens = dict(re.findall(r"^\| `--([\w-]+)` \| `([^`]+)` \|", _section(md, "Design tokens"), re.M))
    family = re.search(r"\*\*Family:\*\* ([^·\n]+)", md)
    dna = {k.strip(): int(v) for k, v in re.findall(r"^\| ([A-Z][\w ]+?) \| (\d+) \|", _section(md, "Visual DNA"), re.M)}
    return {"tokens": tokens, "family": family.group(1).strip() if family else "", "dna": dna}


# ── tokens ───────────────────────────────────────────────────────────────


def _css_tokens(css: dict[str, str], slug: str) -> dict[str, str]:
    tokens: dict[str, str] = {}
    for name in ("specimen", "studies", "refinements"):
        for m in re.finditer(r"(?:^|[}\s,])\." + re.escape(slug) + r"\s*\{([^}]*)\}", css[name]):
            for key, value in re.findall(r"--([\w-]+)\s*:\s*([^;]+)", m.group(1)):
                tokens[key] = value.strip()
    return tokens


def _css_trait(css: dict[str, str], slug: str, prop: str) -> str:
    """The most common value of `prop` in the style's own rules (`.slug ...{}`), or ""."""
    counts: dict[str, int] = {}
    for text in css.values():
        for m in re.finditer(r"\." + re.escape(slug) + r"\b[^{}]*\{([^}]*)\}", text):
            for value in re.findall(rf"(?:^|;)\s*{prop}\s*:\s*([^;]+)", m.group(1)):
                value = value.strip().removesuffix("!important").strip()
                if "var(" in value or re.fullmatch(r"none|inherit|initial|0|(?:0(?:px)?\s*)+", value):
                    continue
                if prop == "border-radius" and "%" in value:  # a round control, not the panel's corner
                    continue
                counts[value] = counts.get(value, 0) + 1
    return max(counts, key=lambda v: (counts[v], -len(v))) if counts else ""


def _hex(value: str) -> str:
    value = value.strip().lower()
    m = re.fullmatch(r"#([0-9a-f]{3,8})", value)
    if not m:
        return value
    digits = m.group(1)
    if len(digits) in (3, 4):
        digits = "".join(c * 2 for c in digits)
    return "#" + digits[:6]


def _luminance(hex_colour: str) -> float:
    h = _hex(hex_colour)
    if not re.fullmatch(r"#[0-9a-f]{6}", h):
        return 1.0
    def channel(c: int) -> float:
        v = c / 255
        return v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4
    r, g, b = (int(h[i:i + 2], 16) for i in (1, 3, 5))
    return 0.2126 * channel(r) + 0.7152 * channel(g) + 0.0722 * channel(b)


def _tokens(slug: str, css_tokens: dict, parsed: dict) -> dict[str, str]:
    raw = dict(parsed.get("tokens") or {})
    raw.update(css_tokens)
    if slug == "her":  # named paper / ink / red in its guide
        raw = {"bg": raw["paper"], "fg": raw["ink"], "surface": raw["warm"], "accent": raw["red"],
               "on-accent": raw["warm"], "edge": raw["rule"], "focus": raw["red-dark"], **css_tokens}
    tokens = {k: _hex(raw[k]) for k in TOKEN_KEYS if k in raw}
    tokens.setdefault("surface", tokens["bg"])
    tokens.setdefault("focus", tokens["accent"])
    tokens.setdefault("edge", tokens["fg"])
    tokens.setdefault("on-accent", "#ffffff" if _luminance(tokens["accent"]) < 0.4 else "#000000")
    missing = [k for k in TOKEN_KEYS if not tokens.get(k)]
    if missing:
        raise SystemExit(f"{slug}: no {missing} token")
    return tokens


# ── fonts ────────────────────────────────────────────────────────────────


def _families(stack: str) -> list[str]:
    return [p.strip().strip("'\"") for p in stack.split(",") if p.strip()]


def _nearest(have: list[int], weight: int) -> int:
    """The nearest weight a family has, heavier first on a tie."""
    return min(have, key=lambda h: (abs(h - weight), -h))


def _font(stack: str, role: str, fonts: dict[str, dict], unlisted: set[str]) -> dict:
    """{stack, family, weights}: `family` is the catalog web font the stack leads with, or ""."""
    names = _families(stack)
    web = next((n for n in names if n in fonts), "")
    # Faces the list cannot load leave the stack: the page falls to the next one.
    kept = [n for n in names if n in fonts or n not in unlisted]
    stack = ", ".join(f"'{n}'" if " " in n or n in fonts else n for n in kept)
    weights: list[int] = []
    if web:
        have = [w["weight"] for w in fonts[web]["weights"]]
        wanted = {"display": [700], "body": [400, 600], "mono": [400]}[role]
        weights = sorted({_nearest(have, w) for w in wanted})
    return {"stack": stack, "family": web, "weights": weights}


# ── page kinds, subjects, translations ───────────────────────────────────


def _page_kinds(slug: str, best_for: str) -> list[str]:
    kinds = [k for k, (first, more) in KIND_TABLE.items() if slug in first or slug in more]
    words = best_for.lower()
    for kind, keys in KIND_WORDS.items():
        if kind not in kinds and any(re.search(rf"\b{re.escape(k)}\b", words) for k in keys):
            kinds.append(kind)
    return [k for k in PAGE_KINDS if k in kinds]


def _subjects(slug: str, best_for: str) -> list[str]:
    words = best_for.lower()
    tags = [s for s, first in SUBJECT_FIRST.items() if slug in first]
    for subject, keys in SUBJECT_WORDS.items():
        if subject not in tags and any(re.search(rf"\b{re.escape(k)}\b", words) for k in keys):
            tags.append(subject)
    return tags


# The source's demo apps show weather, energy and transit: a sentence about
# that content says nothing about another page's layout.
_DEMO_CONTENT = re.compile(
    r"fixture|specimen|supplied|study|weather|temperature|electric|energy|transit|rail|consumption|forecast|"
    r"advisory|outage|edition|atmosphere|reading-list",
    re.I,
)
_APP_KIND = {"Pulse": "dashboard", "The Daily": "report", "Archive": "tool"}


def _app_translations(text: str, slug: str, source_name: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for sentence in _sentences(_renamed(text, slug, source_name)):
        for app, kind in _APP_KIND.items():
            if sentence.startswith(app + " ") and kind not in out:
                rest = sentence[len(app):].strip()
                if BANNED.search(rest) or _DEMO_CONTENT.search(rest):
                    continue
                rest = re.sub(r"\b(?:Pulse|The Daily|Archive)\b", "the page", rest)
                out[kind] = "as the style lays it out, the page " + rest
    return out


def _deck(tokens: dict, display: str, dna: dict, dark: bool) -> str:
    rigid = dna.get("Structural rigidity", 50) >= 70
    loud = dna.get("Visual expressiveness", 50) >= 60
    dense = dna.get("Information density", 50) >= 70
    title = (f"title slide: the claim in {display} at 160-240px, flush left on a visible grid, one "
             f"{tokens['accent']} mark" if rigid else
             f"title slide: the claim in {display} at 160-280px, composed off-centre, with the accent "
             f"{tokens['accent']} as a field or shape")
    section = (f"section slides: a full-bleed {tokens['accent']} field with a large section number in "
               f"{tokens['on-accent']}" if loud else
               f"section slides: a large section number and a hairline rule in {tokens['edge']}, much empty space")
    data = ("data slides: one chart, the key series in the accent, the rest in the ink at lower contrast, "
            + ("labels and figures in tabular numerals" if dense else "two or three direct labels, no legend"))
    quote = f"quote slides: the quote in {display} at 72-96px, the source small below"
    ground = "dark ground throughout" if dark else "light ground throughout"
    return f"{ground}; {title}; {section}; {data}; {quote}. Carry the grammar and signature moves onto every slide."


def _dashboard(display: str, dna: dict) -> str:
    dense = dna.get("Information density", 50) >= 70
    return (f"lead with the number that matters in {display} at 3-6x the body size; "
            + ("dense rows aligned on a common axis, figures in tabular numerals"
               if dense else "a few large readings with room around them")
            + "; the key series in the accent, the rest quiet.")


def _report(display: str, body: str, dna: dict) -> str:
    dense = dna.get("Information density", 50) >= 70
    return (f"one reading column of about 72 characters in {body}, headings in {display}; "
            + ("notes, figures and sources in a narrow margin beside it" if dense
               else "generous space between sections, charts set in the prose") + ".")


def _tool(dna: dict) -> str:
    rigid = dna.get("Structural rigidity", 50) >= 70
    return ("controls labelled and grouped by task; "
            + ("a list and its inspector side by side on a strict grid" if rigid
               else "one task per panel, the primary action in the accent") + ".")


def _landing(tokens: dict, display: str, dna: dict) -> str:
    loud = dna.get("Visual expressiveness", 50) >= 60
    hero = (f"a hero whose headline in {display} fills 35-55% of the first screen"
            if loud else f"a hero with a large {display} headline and one short line under it")
    return (f"the page: {hero}, one {tokens['accent']} call to action; then proof, how it works and a "
            "closing call to action, each section in the style's grammar and as finished as the first.")


def _event(tokens: dict, display: str, dna: dict) -> str:
    ornate = dna.get("Ornamentation", 30) >= 50
    return (f"the page: a poster first screen with what, when and where in {display} at poster scale, "
            + ("the style's ornament framing it, " if ornate else "flat colour fields to the edges, ")
            + f"the accent {tokens['accent']} on the date; details and the call to act below.")


def _signature(grammar: str, dos: list[str]) -> list[str]:
    """What makes the style recognisable at a glance: its "do" rows, then its grammar."""
    moves = list(dos[:3])
    for sentence in _sentences(grammar):
        if len(moves) >= 2:
            break
        moves.append(sentence)
    return moves


# ── main ─────────────────────────────────────────────────────────────────


# Mood words, for the cards' search: from each style's visual DNA (0-100),
# family and colours, plus a curated few. About 18 words in all.
MOODS_CURATED = {
    "luxury-editorial": ["luxury", "elegant"], "art-deco": ["luxury", "elegant"], "letterpress": ["elegant", "warm"],
    "modernist-book": ["elegant"], "editorial": ["elegant"], "japanese-minimalism": ["calm", "elegant"],
    "corporate-memphis": ["playful", "corporate"], "memphis": ["playful"], "y2k": ["playful", "futuristic"],
    "punk-zine": ["bold"], "anti-design": ["bold"], "cyberpunk": ["futuristic", "bold"],
    "institutional-modernism": ["corporate"], "clinical-futurism": ["futuristic"],
}
_MOOD_FAMILIES = {
    "Digital archaeology": ["retro"], "Speculative futurism": ["retro", "futuristic"], "Publishing": ["editorial"],
}


def _warm(hex_colour: str, lean: int) -> bool:
    """Whether a colour leans red-yellow by at least `lean` (0-255)."""
    r, g, b = (int(hex_colour[i:i + 2], 16) for i in (1, 3, 5))
    return r - b >= lean and r >= g


def _moods(slug: str, family: str, dna: dict, tokens: dict, dark: bool) -> list[str]:
    """Two or more mood words, in a fixed order."""
    rigid, ornate, dense = (dna.get(k, 50) for k in ("Structural rigidity", "Ornamentation", "Information density"))
    tactile, loud, geometric, colourful = (dna.get(k, 50) for k in (
        "Physical materiality", "Visual expressiveness", "Geometric abstraction", "Chromatic richness"))
    rules = {
        "playful": loud >= 70 and colourful >= 60, "expressive": loud >= 65,
        "calm": ornate <= 30 and dense <= 60 and loud < 60, "minimal": ornate <= 20 and colourful <= 35,
        "serious": rigid >= 70 and loud <= 40, "corporate": rigid >= 70 and loud <= 35 and colourful <= 45,
        "technical": dense >= 70 and rigid >= 60, "tactile": tactile >= 60, "geometric": geometric >= 75,
        "colourful": colourful >= 70, "bold": loud >= 60 and (colourful >= 60 or geometric >= 70),
        "warm": _warm(tokens["bg"], 10) or (_warm(tokens["accent"], 60) and colourful >= 50), "dark": dark,
    }
    moods = [m for m, ok in rules.items() if ok] + _MOOD_FAMILIES.get(family, []) + MOODS_CURATED.get(slug, [])
    if len(set(moods)) < 2:
        moods += ["expressive" if loud >= 50 else "calm", "tactile" if tactile >= 40 else "minimal"]
    return sorted(set(moods), key=moods.index)


def _fetch(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "anton-style-catalog"})
    with urllib.request.urlopen(request, timeout=30) as response:  # noqa: S310 — fixed https URLs
        return response.read()


def fetch_sources(cache: Path) -> None:
    """The guides and stylesheets into `cache`, each fetched once."""
    wanted = {f"md/{slug}.md": f"{SOURCE}/docs/styles/{slug}.md" for slug in TABLE}
    wanted |= {f"{name}.css": f"{SOURCE}/assets/{name}.css" for name in STYLESHEETS}
    for rel, url in wanted.items():
        target = cache / rel
        if not target.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(_fetch(url))


def build(src: Path, fonts: dict[str, dict]) -> dict:
    css = {n: (src / f"{n}.css").read_text(encoding="utf-8") for n in STYLESHEETS}
    # Families some stack names that the verified list does not carry: dropped from stacks.
    unlisted = {
        name for text in css.values() for stack in re.findall(r"--font[\w-]*\s*:\s*([^;}]+)", text)
        for name in _families(stack) if name not in fonts and name[0].isupper() and name not in _SYSTEM_FACES
    }
    styles, renamed = [], []
    for slug in sorted(TABLE):
        md = (src / "md" / f"{slug}.md").read_text(encoding="utf-8")
        p = _parse_md(md)
        source_name = md.splitlines()[0].lstrip("# ").strip()
        name = RENAMES.get(slug) or SHORT_NAMES.get(slug) or source_name
        tier, best_for = TABLE[slug]
        tokens = _tokens(slug, _css_tokens(css, slug), p)
        raw = {**(p.get("tokens") or {}), **_css_tokens(css, slug)}
        body_stack, display_stack = FONT_OVERRIDES.get(slug) or (
            raw.get("font") or "Arial, Helvetica, sans-serif",
            raw.get("font-display") or raw.get("font") or "Arial, Helvetica, sans-serif",
        )
        mono_stack = raw.get("font-mono") or f"'IBM Plex Mono', {SYSTEM_MONO}"
        fonts_rec = {
            "display": _font(display_stack, "display", fonts, unlisted),
            "body": _font(body_stack, "body", fonts, unlisted),
            "mono": _font(mono_stack, "mono", fonts, unlisted),
        }
        dna = p.get("dna") or {}
        overview = re.sub(r"^Original study (?:that )?", "", _section(md, "Overview").split("\n\n")[0])
        summary = LOOKS.get(slug) or _clean(overview[:1].upper() + overview[1:], slug, source_name, limit=170)
        grammar = _clean(_section(md, "Visual grammar"), slug, source_name, limit=420)
        rows = re.findall(r"^\|(.*)\|(.*)\|\s*$", _section(md, "Do and do not"), re.M)[2:]
        dos, donts = [], []
        for do, dont in rows:
            for text, bucket in ((do, dos), (dont, donts)):
                kept = _clean(text, slug, source_name)
                if kept and kept not in dos + donts and len(bucket) < 3:
                    bucket.append(kept)
        motion = _clean(_section(md, "Motion"), slug, source_name, limit=220)
        if motion.lower().startswith("- no style-specific") or "No style-specific" in motion:
            motion = "none of its own; state changes show in text or a status region."
        dark = _luminance(tokens["fg"]) > _luminance(tokens["bg"])
        signature = _signature(grammar, dos)
        display_name = fonts_rec["display"]["family"] or _families(fonts_rec["display"]["stack"])[0]
        body_name = fonts_rec["body"]["family"] or _families(fonts_rec["body"]["stack"])[0]
        laid_out = _app_translations(_section(md, "Application translations"), slug, source_name)
        translations = {
            "dashboard": _dashboard(display_name, dna), "report": _report(display_name, body_name, dna),
            "tool": _tool(dna),
        }
        for kind, text in laid_out.items():
            translations[kind] += " " + text[0].upper() + text[1:]
        translations["deck"] = _deck(tokens, display_name, dna, dark)
        translations["landing"] = _landing(tokens, display_name, dna)
        translations["event"] = _event(tokens, display_name, dna)
        kinds = _page_kinds(slug, best_for) if tier != Q else []
        suits = best_for or "when asked for by name or look"
        one_line = f"{slug}: {name}, {summary[0].lower() + summary[1:].rstrip('.')}; suits {suits}."
        display, body = fonts_rec["display"], fonts_rec["body"]
        styles.append({
            "slug": slug, "name": name, "family": p.get("family") or "", "scheme": "dark" if dark else "light",
            "moods": _moods(slug, p.get("family") or "", dna, tokens, dark),
            "tier": "asked" if tier == Q else "auto", "expressive": tier == E,
            "page_kinds": kinds, "subjects": _subjects(slug, best_for) if tier != Q else [],
            "summary": summary, "one_line": one_line, "tokens": tokens,
            "fonts": fonts_rec, "grammar": grammar, "signature": signature, "do": dos, "dont": donts,
            "motion": motion, "translations": translations,
            "card": {
                "radius": _css_trait(css, slug, "border-radius"),
                "shadow": _css_trait(css, slug, "box-shadow"),
                "border": _css_trait(css, slug, "border"),
                # The display face cut for the cards (`--card-fonts`), or "".
                "font": card_font_name(display["family"], max(display["weights"])) if display["family"] else "",
                # The body face cut to the letters of its name (`--card-fonts`), or "".
                "body_font": card_font_name(body["family"], _nearest(body["weights"], 400), "name")
                if body["family"] else "",
                # The showroom screenshots (`--previews`), by app; the same names
                # under card_thumbs/ at 240 px (`--thumbs`).
                "previews": {app: preview_name(app, slug) for app in PREVIEW_APPS},
            },
        })
        if slug in RENAMES:
            renamed.append(f"{RENAMES[slug]} ({source_name})")
    return {
        "credits": (
            f"Adapted from the interfaces collection ({SOURCE}), MIT licence: its code, writing and art. "
            "Fonts are Fontsource packages under the SIL Open Font License, loaded from jsDelivr at pinned "
            "versions. Styles named after a product, company, person or film carry a new name: "
            + ", ".join(renamed) + "."
        ),
        "page_kinds": {kind: {"first": first, "expressive": more} for kind, (first, more) in KIND_TABLE.items()},
        "styles": styles,
    }


_SYSTEM_FACES = {
    "Arial", "Helvetica", "Helvetica Neue", "Georgia", "Times New Roman", "Courier New", "Menlo", "Consolas",
    "Verdana", "Trebuchet MS", "Century Gothic", "Avenir", "Avenir Next", "Futura", "Segoe UI", "Arial Black",
    "Arial Narrow", "Gill Sans", "Palatino", "Optima", "Didot", "Clear Sans", "Monaco", "Lucida Grande",
    "Tahoma", "Geneva", "Charter", "Cambria", "Calibri", "Baskerville", "Hoefler Text", "Rockwell",
    "Franklin Gothic Medium", "Impact", "American Typewriter", "Courier", "SF Mono", "Roboto Mono",
}


def _sri(data: bytes) -> str:
    return "sha384-" + base64.b64encode(hashlib.sha384(data).digest()).decode()


def cut_card_fonts(catalog: dict, fonts: dict[str, dict]) -> None:
    """Each display face the catalog uses cut to basic Latin, and each body
    face to the letters of its name, for the style cards."""
    from fontTools import subset

    out = OUT_DIR / "card_fonts"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    wanted = set()
    for style in catalog["styles"]:
        display, body = style["fonts"]["display"], style["fonts"]["body"]
        if style["card"]["font"]:
            wanted.add((display["family"], max(display["weights"]), style["card"]["font"], "--unicodes=U+0020-007E"))
        if style["card"]["body_font"]:
            wanted.add((body["family"], _nearest(body["weights"], 400), style["card"]["body_font"],
                        f"--text={body['family']}"))
    for family, weight, name, glyphs in sorted(wanted):
        entry = next(w for w in fonts[family]["weights"] if w["weight"] == weight)
        data = _fetch(entry["woff2"])
        if _sri(data) != entry["woff2_sri"]:
            raise SystemExit(f"{entry['woff2']}: hash differs from the verified list")
        source = out / "_source.woff2"
        source.write_bytes(data)
        target = out / name
        subset.main([
            str(source), glyphs, "--flavor=woff2", "--layout-features=kern,liga",
            "--no-hinting", "--desubroutinize", f"--output-file={target}",
        ])
        source.unlink()


def card_font_name(family: str, weight: int, cut: str = "") -> str:
    return re.sub(r"[^a-z0-9]+", "-", family.lower()).strip("-") + f"-{weight}" + (f"-{cut}" if cut else "") + ".woff2"


# The showroom pages the cards preview, and what hides the showroom's own
# navigation and frame labels.
PREVIEW_APPS = ("pulse", "daily")
_PREVIEW_HIDE = "nav.spec-nav, .outside > *, .colophon, summary.apple svg { visibility: hidden !important; }"
PREVIEW_WIDTH, PREVIEW_QUALITY = 560, 60
# The short forms of renamed styles' source names a page's text may carry,
# besides the full source name and the slug.
SOURCE_TERMS = {
    "windows95": ["Windows 95"], "windows31": ["Windows 3.1"], "macintosh": ["Macintosh"], "aqua": ["Aqua"],
    "amiga": ["Amiga"], "os2": ["OS/2"], "nextstep": ["NeXTSTEP"], "palm": ["Palm"], "atari-st": ["Atari"],
    "xerox-star": ["Xerox"], "msdos": ["MS-DOS"], "borland": ["Borland", "Turbo Vision"], "hypercard": ["HyperCard"],
    "unix-workstation": ["Unix Workstation"], "lcars": ["LCARS"], "nosedive": ["Nosedive"], "her": ["Her"],
    "retro": ["Giscardpunk"], "frutiger-aero": ["Frutiger Aero"], "braun": ["Braun"], "olivetti": ["Olivetti"],
    "material": ["Material"],
}
# Source names that are also plain words: rewritten on their own style's page only.
_COMMON_WORDS = {"her", "palm", "material", "aqua", "retro"}
# Showroom kickers, dropped from the text: a "<name> / (independent) study" label whole; the
# parts of "<name> / Original software interpretation", "08 Dec 2026 /
# Simulation", "Fictional edition / 01" or "Northbank · fixed fictional readings"
# that say so.
_KICKER_LABEL = r"/[^/]*\bstudy\s*$"
_KICKER_PART = r"original software interpretation|simulation|fictional"
# Rewrites the page's text (text nodes, placeholders, labels, values), then
# returns the text a screenshot can show, for the check.
_REWRITE_JS = r"""([terms, label, part]) => {
  const word = (t) => new RegExp("(?<![\\w/-])" + t.replace(/[.*+?^${}()|[\]\\]/g, "\\$&") + "(?![\\w/-])", "gi");
  const rules = terms.map(([t, to]) => [word(t), to]);
  const whole = new RegExp(label, "i"), some = new RegExp(part, "i");
  const fix = (text) => {
    for (const [re, to] of rules) text = text.replace(re, to);
    if (text.length <= 90 && whole.test(text)) return "";
    if (text.length <= 90 && some.test(text)) {
      text = text.split(/\s*[\/·|]\s*/).filter((p) => !some.test(p)).join(" / ");
    }
    return text;
  };
  const walk = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  for (let n = walk.nextNode(); n; n = walk.nextNode()) n.nodeValue = fix(n.nodeValue);
  for (const e of document.querySelectorAll("[placeholder], [aria-label], [title]"))
    for (const a of ["placeholder", "aria-label", "title"]) if (e.hasAttribute(a)) e.setAttribute(a, fix(e.getAttribute(a)));
  for (const e of document.querySelectorAll("input, textarea")) e.value = fix(e.value);
  const shown = [...document.querySelectorAll("[placeholder], input, textarea")].filter((e) => e.checkVisibility({visibilityProperty: true}));
  return [document.body.innerText, ...shown.map((e) => (e.getAttribute("placeholder") || "") + " " + (e.value || ""))].join("\n");
}"""


def preview_name(app: str, slug: str) -> str:
    return f"{app}-{slug}.webp"


def _source_terms(src: Path, slug: str) -> list[tuple[str, str, str]]:
    """(term, display name, owner slug) for the renamed styles, longest term first, for `slug`'s page."""
    terms = []
    for owner, name in RENAMES.items():
        source = (src / "md" / f"{owner}.md").read_text(encoding="utf-8").splitlines()[0].lstrip("# ").strip()
        for term in {source, owner, *SOURCE_TERMS.get(owner, ())}:
            if owner == slug or term.lower() not in _COMMON_WORDS:
                terms.append((term, name, owner))
    return sorted(terms, key=lambda t: -len(t[0]))


THUMB_WIDTH, THUMB_QUALITY = 240, 45


def make_thumbs(catalog: dict) -> None:
    """Each preview at `THUMB_WIDTH`, for the cards' browser of every style."""
    from PIL import Image

    out = OUT_DIR / "card_thumbs"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    for style in catalog["styles"]:
        for name in style["card"]["previews"].values():
            with Image.open(OUT_DIR / "card_previews" / name) as preview:
                thumb = preview.convert("RGB").resize((THUMB_WIDTH, THUMB_WIDTH * 800 // 1280), Image.LANCZOS)
            thumb.save(out / name, "WEBP", quality=THUMB_QUALITY, method=6)


def capture_previews(catalog: dict, src: Path) -> None:
    """Each style's showroom pages, top fold, as small webp files, with
    the source names of renamed styles rewritten to the catalog's names and
    the showroom's kickers dropped. Fails if a source name is left."""
    import asyncio
    import io

    from PIL import Image
    from playwright.async_api import async_playwright

    out = OUT_DIR / "card_previews"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)

    async def run() -> None:
        async with async_playwright() as p:
            browser = await p.chromium.launch(channel="chrome")
            page = await browser.new_page(viewport={"width": 1280, "height": 800})
            for style in catalog["styles"]:
                terms = _source_terms(src, style["slug"])
                for app, name in style["card"]["previews"].items():
                    await page.goto(f"{SOURCE}/showroom/{app}-{style['slug']}.html", wait_until="networkidle")
                    await page.add_style_tag(content=_PREVIEW_HIDE)
                    left = await page.evaluate(_REWRITE_JS, [[[t, n] for t, n, _ in terms], _KICKER_LABEL, _KICKER_PART])
                    found = sorted({t for t, _, _ in terms
                                    if re.search(rf"(?<![\w/-]){re.escape(t)}(?![\w/-])", left, re.I)})
                    if found:
                        hits = [left[max(0, m.start() - 40):m.end() + 40] for t in found
                                for m in re.finditer(rf"(?<![\w/-]){re.escape(t)}(?![\w/-])", left, re.I)][:5]
                        raise SystemExit(f"{app}-{style['slug']}: source names left after the rewrite: {hits}")
                    await page.evaluate("document.fonts.ready")
                    shot = Image.open(io.BytesIO(await page.screenshot())).convert("RGB")
                    shot = shot.resize((PREVIEW_WIDTH, PREVIEW_WIDTH * 800 // 1280), Image.LANCZOS)
                    shot.save(out / name, "WEBP", quality=PREVIEW_QUALITY, method=6)
            await browser.close()

    asyncio.run(run())


def trim_fonts(fonts: dict, catalog: dict) -> dict:
    """`fonts` (fonts.json) with only the weights a page can load: each style's,
    and for its monospaced family the display and body weights a brand that
    asks for monospaced type uses (`styles.render`)."""
    used: dict[str, set[int]] = {}
    for style in catalog["styles"]:
        for spec in style["fonts"].values():
            if spec["family"]:
                used.setdefault(spec["family"], set()).update(spec["weights"])
        mono = style["fonts"]["mono"]["family"]
        if mono:
            have = [w["weight"] for w in fonts["families_by_name"][mono]["weights"]]
            used[mono].update(_nearest(have, w) for w in (700, 400))
    kept = []
    for family in fonts["families"]:
        weights = [w for w in family["weights"] if w["weight"] in used.get(family["family"], ())]
        if weights:
            kept.append({**family, "weights": weights})
    return {"note": fonts["note"], "families": kept}


def main(argv: list[str]) -> None:
    fonts = json.loads(FONTS_PATH.read_text(encoding="utf-8"))
    by_name = {f["family"]: f for f in fonts["families"]}
    fetch_sources(CACHE_DIR)
    catalog = build(CACHE_DIR, by_name)
    (OUT_DIR / "catalog.json").write_text(
        json.dumps(catalog, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    trimmed = trim_fonts({**fonts, "families_by_name": by_name}, catalog)
    FONTS_PATH.write_text(json.dumps(trimmed, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    if "--card-fonts" in argv:
        cut_card_fonts(catalog, by_name)
    if "--previews" in argv:
        capture_previews(catalog, CACHE_DIR)
    if "--thumbs" in argv or "--previews" in argv:
        make_thumbs(catalog)
    weights = sum(len(f["weights"]) for f in trimmed["families"])
    print(f"wrote {len(catalog['styles'])} styles; fonts.json: {len(trimmed['families'])} families, "
          f"{weights} weights, {2 * weights} URLs")


if __name__ == "__main__":
    main(sys.argv[1:])
