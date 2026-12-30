"""Which styles fit a request: pure code, no model (ENG-5738).

`shortlist` ranks the catalog for a page kind, its subjects and any look the
user named (`query_score`), inside the org's allowed styles and away from the
styles recent artifacts got, so two requests of the same kind don't come out
alike; `ranking` puts every other style after it. `page_kind_of` and
`subjects_of` read those inputs from the request's own words.
"""

from __future__ import annotations

import re

from . import catalog

MAX_SHORTLIST = 6
# The page kinds a style is translated for, from the catalog's table.
PAGE_KINDS = tuple(catalog.page_kinds())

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


def page_kind_of(*texts: str | None, default: str = "report") -> str:
    """The request's page kind, from its words; `default` when nothing names one."""
    from anton.core.artifacts.presentation_guidance import is_presentation_request

    if is_presentation_request(*texts):
        return "deck"
    text = " ".join(t or "" for t in texts)
    for kind, pattern in _KIND_WORDS:
        if pattern.search(text):
            return kind
    return default


def subjects_of(*texts: str | None) -> list[str]:
    """The subject tags the request's words carry, in a fixed order."""
    text = " ".join(t or "" for t in texts)
    return [k for k, pattern in _SUBJECT_RES.items() if pattern.search(text)]


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def query_score(style: dict, query: str) -> int:
    """How well `style` matches the search words in `query`: 0 unless every
    word starts a word of its name (3), moods (2), or summary, family, page
    kinds or subjects (1); the best field per word, summed. The cards'
    search box scores the same way."""
    fields = (
        (3, set(_words(style["name"]))), (2, set(style["moods"])),
        (1, set(_words(" ".join([style["summary"], style["family"], *style["page_kinds"], *style["subjects"]])))),
    )
    total = 0
    for word in _words(query):
        best = max((weight for weight, words in fields if any(w.startswith(word) for w in words)), default=0)
        if not best:
            return 0
        total += best
    return total


def _scored(page_kind: str, subjects, allowed, recent, query: str) -> list[tuple[str, bool]]:
    """(slug, fit to shortlist) for every style the org allows, best first."""
    allow = [s for s in (allowed or ()) if catalog.is_slug(s)]
    pool = allow or catalog.slugs()
    table = catalog.page_kinds().get(page_kind, {})
    first, more = table.get("first", []), table.get("expressive", [])
    loud = "expressive" in subjects
    recency: dict[str, int] = {}
    for i, slug in enumerate(recent):
        recency[slug] = recency.get(slug, 0) + max(10, 45 - 8 * i)
    scored: list[tuple[int, int, str, bool]] = []
    for order, slug in enumerate(pool):
        style = catalog.get(slug)
        if style is None:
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
        if query:
            score += 40 * query_score(style, query)
        fits = (score > 0 or bool(allow)) and (style["tier"] != "asked" or bool(allow))
        scored.append((-(score - recency.get(slug, 0)), order, slug, fits))
    return [(slug, fits) for _, _, slug, fits in sorted(scored)]


def shortlist(
    page_kind: str,
    subjects: "list[str] | tuple[str, ...]" = (),
    allowed: "list[str] | tuple[str, ...] | None" = None,
    recent: "list[str] | tuple[str, ...]" = (),
    query: str = "",
) -> list[str]:
    """At most `MAX_SHORTLIST` slugs for `page_kind`, best first. Deterministic.

    `allowed` is the org's list ([] or None: every style); `recent` the
    styles of the latest artifacts, newest first, which rank lower the more
    recently they were used; `query` the words of a look the user asked for
    (`query_score`). Styles only shown when asked for by name never appear,
    unless the org allows nothing else.
    """
    return [slug for slug, fits in _scored(page_kind, subjects, allowed, recent, query) if fits][:MAX_SHORTLIST]


def ranking(
    page_kind: str,
    subjects: "list[str] | tuple[str, ...]" = (),
    allowed: "list[str] | tuple[str, ...] | None" = None,
    recent: "list[str] | tuple[str, ...]" = (),
    query: str = "",
) -> list[str]:
    """Every style the org allows: the shortlist first, then the rest by the same score."""
    short = shortlist(page_kind, subjects, allowed, recent, query)
    return short + [slug for slug, _ in _scored(page_kind, subjects, allowed, recent, query) if slug not in short]


__all__ = ["MAX_SHORTLIST", "PAGE_KINDS", "page_kind_of", "query_score", "ranking", "shortlist", "subjects_of"]
