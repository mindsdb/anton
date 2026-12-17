"""Which styles fit a request: pure code, no model (ENG-5738).

`shortlist` ranks the catalog for a page kind and its subjects, inside the
org's allowed styles and away from the styles recent artifacts got, so two
requests of the same kind don't come out alike. `page_kind_of` and
`subjects_of` read those inputs from the request's own words.
"""

from __future__ import annotations

import re

from . import catalog

PAGE_KINDS = ("dashboard", "report", "landing", "deck", "event", "tool")
MAX_SHORTLIST = 6

# The ticket's starting points per page kind: first choices, then the
# expressive ones, which lead only when the request has energy.
_KIND_TABLE: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "dashboard": (("dark-industrial", "instrumentation", "swiss", "bento", "post-dashboard", "monochrome",
                   "scientific-rationalism"), ("high-tech", "mechanical-digitalism", "clinical-futurism", "cyberpunk")),
    "report": (("editorial", "modernist-book", "scientific-publishing", "technical-manual", "institutional-modernism",
                "quiet-computing"), ("luxury-editorial", "archival-design", "cartographic", "isotype", "academic")),
    "landing": (("bento", "swiss", "flat", "soft-ui", "glass", "luxury-editorial"),
                ("brutal", "clay", "y2k", "frutiger-aero", "digital-maximalism", "typographic-maximalism",
                 "space-age", "solarpunk")),
    "deck": (("swiss", "editorial", "luxury-editorial", "ulm", "bauhaus", "isotype"),
             ("de-stijl", "constructivism", "new-wave", "art-deco", "memphis", "brutal", "typographic-maximalism")),
    "event": (("memphis", "art-deco", "letterpress", "bauhaus"),
              ("punk-zine", "new-wave", "constructivism", "deconstructivism", "anti-design", "arts-crafts")),
    "tool": (("material", "flat", "soft-ui", "braun", "olivetti", "japanese-minimalism"),
             ("neumorphism", "domestic-futurism", "spatial-computing")),
}

# A request's subject, from its words. The `expressive` tag is the request's
# energy, which lets the expressive styles lead.
_SUBJECT_WORDS: dict[str, str] = {
    "finance": r"financ\w*|revenue|profit|budget|invest\w*|stock\w*|earnings|bank\w*|fund\w*|portfolio",
    "health": r"health\w*|medic\w*|clinic\w*|patient\w*|hospital\w*|wellness|wellbeing|care",
    "climate": r"climate|carbon|emission\w*|sustainab\w*|renewable\w*|solar|esg|energy",
    "kids": r"kids?|children|child|school|toys?",
    "consumer": r"consumer|shop\w*|retail|e-?commerce|app launch",
    "luxury": r"luxury|fashion|premium|jewel\w*|couture|hotel\w*",
    "engineering": r"engineer\w*|infrastructure|devops|runbook|api|hardware|manufactur\w*",
    "government": r"government|civic|public sector|city|municipal\w*|policy|ministry",
    "research": r"research|study|paper|scien\w*|lab\b|academic\w*|experiment\w*",
    "maps": r"maps?|geograph\w*|regions?|countr(?:y|ies)|locations?|routes?",
    "quantities": r"quantit\w*|how many|counts?|population|census|statistic\w*",
    "security": r"security|cyber\w*|threat\w*|breach\w*",
    "gaming": r"gam(?:e|es|ing)|esports?",
    "music": r"music|band|album|concert|festival|gig",
    "food": r"food|restaurant|menu|recipe\w*|cafe|bakery|wine",
    "architecture": r"architect\w*|building\w*|real estate",
    "history": r"history|historic\w*|archive\w*|heritage|museum",
    "expressive": r"bold|fun|playful|loud|wild|vibrant|energetic|edgy|launch|party|hype|exciting|striking|daring",
}
_SUBJECT_RES = {k: re.compile(rf"\b(?:{v})\b", re.I) for k, v in _SUBJECT_WORDS.items()}

_KIND_WORDS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("event", re.compile(r"\b(?:event|poster|invitation|invite|wedding|party|conference|festival|meetup|"
                         r"concert|flyer|gala|webinar)\b", re.I)),
    ("landing", re.compile(r"\b(?:landing|homepage|home page|website|web site|product page|marketing page|"
                           r"launch page|portfolio|site for)\b", re.I)),
    ("dashboard", re.compile(r"\b(?:dashboard|monitor\w*|kpis?|metrics|tracker|ops|observability)\b", re.I)),
    ("tool", re.compile(r"\b(?:tool|app|calculator|form|editor|planner|todo|to-do|converter|generator|"
                        r"checklist|quiz|game)\b", re.I)),
    ("report", re.compile(r"\b(?:report|brief|briefing|summary|analysis|article|essay|newsletter|memo|"
                          r"explainer|document|guide|study|review)\b", re.I)),
)


def page_kind_of(*texts: str | None) -> str:
    """The request's page kind, from its words; a report when nothing says otherwise."""
    from anton.core.artifacts.presentation_guidance import is_presentation_request

    if is_presentation_request(*texts):
        return "deck"
    text = " ".join(t or "" for t in texts)
    for kind, pattern in _KIND_WORDS:
        if pattern.search(text):
            return kind
    return "report"


def subjects_of(*texts: str | None) -> list[str]:
    """The subject tags the request's words carry, in a fixed order."""
    text = " ".join(t or "" for t in texts)
    return [k for k, pattern in _SUBJECT_RES.items() if pattern.search(text)]


def shortlist(
    page_kind: str,
    subjects: "list[str] | tuple[str, ...]" = (),
    allowed: "list[str] | tuple[str, ...] | None" = None,
    recent: "list[str] | tuple[str, ...]" = (),
) -> list[str]:
    """At most six slugs for `page_kind`, best first. Deterministic.

    `allowed` is the org's list ([] or None: every style); `recent` the
    styles of the latest artifacts, newest first, which rank lower the more
    recently they were used. Styles only shown when asked for by name never
    appear, unless the org allows nothing else.
    """
    allow = [s for s in (allowed or ()) if catalog.is_slug(s)]
    pool = allow or catalog.slugs()
    first, more = _KIND_TABLE.get(page_kind, ((), ()))
    loud = "expressive" in subjects
    recency: dict[str, int] = {}
    for i, slug in enumerate(recent):
        recency[slug] = recency.get(slug, 0) + max(10, 45 - 8 * i)
    scored: list[tuple[int, int, str]] = []
    for order, slug in enumerate(pool):
        style = catalog.get(slug)
        if style is None or (style["tier"] == "asked" and not allow):
            continue
        score = 0
        if slug in first:
            score += 100 - 3 * first.index(slug) - (25 if loud else 0)
        elif slug in more:
            score += 70 - 3 * more.index(slug) + (40 if loud else 0)
        elif page_kind in style["page_kinds"]:
            score += 45 + (15 if loud and style.get("expressive") else 0)
        for subject in subjects:
            if subject in style["subjects"]:
                score += 60
        if score <= 0 and not allow:
            continue
        scored.append((-(score - recency.get(slug, 0)), order, slug))
    return [slug for _, _, slug in sorted(scored)[:MAX_SHORTLIST]]


__all__ = ["MAX_SHORTLIST", "PAGE_KINDS", "page_kind_of", "shortlist", "subjects_of"]
