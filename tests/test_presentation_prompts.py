"""Every page builder carries the craft rules; only a deck's build carries the deck rules (ENG-5126)."""
import json
import re
from types import SimpleNamespace

import pytest

from anton.core.artifacts.presentation_guidance import (
    CRAFT_GUIDANCE,
    PRESENTATION_GUIDANCE,
    is_presentation_request,
)
from anton.core.llm.provider import LLMResponse, StreamComplete
from anton.core.tools.generate_artifact import component_page, fast_static, observed_data, prompts
from anton.core.tools.generate_artifact.state import BrowserCheck, GenState


@pytest.mark.parametrize("builder", [prompts.build_subagent_system_prompt, prompts.build_frontend_system_prompt])
def test_every_page_builder_carries_the_craft_rules_once(builder, tmp_path):
    assert builder(tmp_path).count(CRAFT_GUIDANCE) == 1


def test_only_a_deck_build_carries_the_deck_rules_after_the_shared_prefix(tmp_path):
    page = prompts.build_subagent_system_prompt(tmp_path)
    deck = prompts.build_subagent_system_prompt(tmp_path, presentation=True)
    assert PRESENTATION_GUIDANCE not in page
    assert deck.count(PRESENTATION_GUIDANCE) == 1
    # Everything before the deck block is the page build's prompt: one cached prefix.
    assert deck.startswith(page[: page.index("## UI language")].rstrip())
    # A fullstack frontend is never a deck.
    assert PRESENTATION_GUIDANCE not in prompts.build_frontend_system_prompt(tmp_path)


@pytest.mark.parametrize(("text", "deck"), [
    ("Make a presentation about Q3", True),
    ("10 slides on our roadmap", True),
    ("a pitch deck for investors", True),
    ("Haz una presentación del trimestre", True),
    ("スライドを作って", True),
    ("Build a realtime NVIDIA stock dashboard", False),
    ("A report on churn by plan", False),
])
def test_a_deck_is_recognised_in_the_request(text, deck):
    assert is_presentation_request(text, None) is deck


def test_the_deck_rules_replace_the_app_defaults_and_load_no_unlisted_web_font():
    # The listed web fonts are WEB FONTS' (test_web_fonts); no other host, @import or @font-face.
    assert "replace the app defaults (the dark theme, the system sans, cards)" in PRESENTATION_GUIDANCE
    assert "without the\n  'dark' theme on a light deck" in PRESENTATION_GUIDANCE
    for rules in (CRAFT_GUIDANCE, PRESENTATION_GUIDANCE):
        assert not re.search(r"fonts\.(googleapis|gstatic)\.com|@import|@font-face", rules)
    palettes = [line for line in PRESENTATION_GUIDANCE.splitlines() if line.count("#") >= 5]
    assert len(palettes) == 11
    for line in palettes:
        assert all(re.fullmatch(r"#[0-9a-f]{6}", c) for c in re.findall(r"#\w+", line))
    for must in ("arrow keys", "counter", "full-screen", "URL hash", "@page", "Speaker notes"):
        assert must in PRESENTATION_GUIDANCE, must


def test_the_craft_rules_are_tight_and_not_repeated_elsewhere():
    for must in ("ONE accent", "4.5:1", "tabular-nums", "spacing scale", "no nested cards",
                 "prefers-reduced-motion", "purple-blue", "backdrop-filter"):
        assert must in CRAFT_GUIDANCE, must
    assert len(CRAFT_GUIDANCE) < 1500
    # Hosts and web fonts are the design rules' and the browser check's to say.
    assert "jsdelivr" not in CRAFT_GUIDANCE.lower() and "web font" not in CRAFT_GUIDANCE


def test_kpi_cards_lead_only_when_the_numbers_are_the_point(tmp_path):
    rules = prompts.build_subagent_system_prompt(tmp_path)
    assert "Hero KPI cards at the top" not in rules
    assert "KPI cards at the top only when a few numbers are the point" in rules


async def test_a_data_backed_deck_skips_the_component_writer(tmp_path, monkeypatch):
    data = {"slides": [{"title": "Q3 results"}]}
    (tmp_path / "observed-data.json").write_text(json.dumps(data))
    html = ("<!doctype html><html lang=\"en\"><head><meta name=\"viewport\" "
            "content=\"width=device-width, initial-scale=1.0\"></head><body><main>Q3 results</main>"
            "<script>m.style.transform=`scale(${Math.min(innerWidth / 1920, innerHeight / 1080)})`</script>"
            "</body></html>")
    calls = []

    async def stream(**kwargs):
        calls.append(kwargs)
        yield StreamComplete(LLMResponse(content=html))

    monkeypatch.setattr(fast_static.verifiers, "verify_frontend_live",
                        lambda *args, **kwargs: BrowserCheck(status="passed"))
    session = SimpleNamespace(history=[], _llm=SimpleNamespace(code_stream=stream))
    state = GenState(session=session, artifact_type="html-app", artifact_path=tmp_path,
                     slug="q3-deck", user_request="Make a presentation about Q3", act_first=True)

    result = await fast_static.run(state)

    assert result["status"] == "generated"
    assert len(calls) == 1  # no round trip that only answers USE_HTML_WRITER
    assert not calls[0]["system"].startswith(component_page.SYSTEM)
    assert calls[0]["system"].count(PRESENTATION_GUIDANCE) == 1
    assert calls[0]["system"].count(CRAFT_GUIDANCE) == 1
    from anton.core.artifacts.deck_fit import ensure_deck_fit

    # The page as written, with the host's fit script (ENG-5521).
    assert observed_data.strip_binding((tmp_path / "index.html").read_text()) == ensure_deck_fit(html)


def test_a_slide_always_fits_the_window_without_scrolling():
    """A deck whose slides grew with their content made people scroll up and
    down to read one."""
    from anton.core.artifacts.presentation_guidance import PRESENTATION_GUIDANCE

    assert "nobody\n  scrolls up or down to read one" in PRESENTATION_GUIDANCE
    # The host scales the marked stage (ENG-5521); the model writes no fit code.
    assert "marked\n  `data-deck-stage`" in PRESENTATION_GUIDANCE
    assert "write no scale, zoom or centring code of your own" in PRESENTATION_GUIDANCE
    assert "transform: scale(min(innerWidth / 1920" not in PRESENTATION_GUIDANCE
    assert "Never let a slide's height\n  follow its content" in PRESENTATION_GUIDANCE
    assert "the\n  whole slide shows without scrolling" in PRESENTATION_GUIDANCE


def test_references_are_plain_and_controls_stay_clear():
    """A deck's controls covered its source line, which named a library and
    a field ("via yfinance for daily OHLC history")."""
    from anton.core.artifacts.presentation_guidance import CRAFT_GUIDANCE, PRESENTATION_GUIDANCE

    assert "Cite sources by\n  publisher and readable date" in CRAFT_GUIDANCE
    assert "never by library,\n  API or field name" in CRAFT_GUIDANCE
    assert "Controls sit in a corner clear\n  of slide content and fade when idle" in PRESENTATION_GUIDANCE


@pytest.mark.parametrize("page,fits", [
    ("<script>s=Math.min(innerWidth/1920, innerHeight/1080); st.style.transform=`scale(${s})`</script>", True),
    ("<style>.stage{transform:scale(min(100vw/1920px,100vh/1080px))}</style>", True),
    ("<script>st.style.transform=`scale(${innerHeight/1080})`</script>", False),
    ("<style>.slide{width:1920px;height:100vh}</style>", False),
])
def test_a_deck_must_scale_to_the_window_both_ways(page, fits):
    """A deck scaled by its height alone ran past the window's right edge."""
    from anton.core.tools.generate_artifact import verifiers

    html = f'<html><head><meta name="viewport" content="width=device-width"></head><body>{page}</body></html>'
    deck = verifiers.verify_frontend(html, is_fullstack=False, presentation=True)
    assert any(e.startswith("A slide must fit the window's width and height") for e in deck.errors) is not fits
    # Only decks are checked.
    page_check = verifiers.verify_frontend(html, is_fullstack=False)
    assert not any(e.startswith("A slide must fit") for e in page_check.errors)


def _luminance(hex_colour):
    channels = [int(hex_colour[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    channels = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
    return 0.2126 * channels[0] + 0.7152 * channels[1] + 0.0722 * channels[2]


def _contrast(a, b):
    la, lb = _luminance(a), _luminance(b)
    return (max(la, lb) + 0.05) / (min(la, lb) + 0.05)


def test_every_deck_palette_reads():
    """Ink, muted text and the text on the accent clear 4.5:1 on their grounds."""
    palettes = [re.findall(r"#[0-9a-f]{6}", line) for line in PRESENTATION_GUIDANCE.splitlines()]
    palettes = [p for p in palettes if len(p) == 6]
    assert palettes
    for background, surface, ink, muted, accent, on_accent in palettes:
        assert _contrast(ink, background) >= 4.5
        assert _contrast(muted, background) >= 4.5
        assert _contrast(on_accent, accent) >= 4.5


def test_the_deck_rules_are_a_starting_kit_not_a_cage():
    """Decks came out plain: the rules read as limits, and nothing said the
    page can do what slide software cannot."""
    assert "a starting kit, not a cage" in PRESENTATION_GUIDANCE
    assert "Only MECHANICS and the\n  checks at the end are fixed" in PRESENTATION_GUIDANCE
    for idea in ("asymmetric grids", "counts up", "stroke-dashoffset", "startViewTransition", "feTurbulence"):
        assert idea in PRESENTATION_GUIDANCE, idea
    pairings = PRESENTATION_GUIDANCE.split("TYPE PAIRINGS", 1)[1].split("Sizes at", 1)[0]
    for name in ("Editorial", "Classic", "Modern", "Fashion", "Swiss", "Geometric", "Slab", "Technical", "Bold"):
        assert f"    {name} " in pairings, name


# cowork-server's `presentations` skill (cowork/skills_builtin/presentations)
# has the agent name a palette and a pairing, and says the generator holds
# the values. Every name it uses must stay defined here.
COWORK_PRESENTATIONS_SKILL_PALETTES = (
    "Sheet and biro", "Frost and slate", "Stone and blueprint",
    "Oxblood and grey", "Charcoal and sage", "Graphite and orange",
)
COWORK_PRESENTATIONS_SKILL_PAIRINGS = ("Editorial", "Classic", "Modern", "Bold")


def test_every_palette_and_pairing_the_cowork_skill_names_is_defined():
    """Renaming or dropping one leaves the agent asking for a look the
    generator no longer knows."""
    palettes = PRESENTATION_GUIDANCE.split("PALETTES", 1)[1].split("TYPE PAIRINGS", 1)[0]
    pairings = PRESENTATION_GUIDANCE.split("TYPE PAIRINGS", 1)[1].split("Sizes at", 1)[0]
    for name in COWORK_PRESENTATIONS_SKILL_PALETTES:
        assert f"    {name} " in palettes, name
    for name in COWORK_PRESENTATIONS_SKILL_PAIRINGS:
        assert f"    {name} " in pairings, name


def test_deck_controls_and_titles_never_cover_text():
    """A deck's controls sat on its footer and a two-line title ran into the
    subtitle under it."""
    assert "never over a footer, source line or title" in PRESENTATION_GUIDANCE
    assert "give a\n  title that may wrap the room for its second line" in PRESENTATION_GUIDANCE
    assert "no text touches other text or the controls" in PRESENTATION_GUIDANCE


def test_the_design_direction_follows_the_page_kind(tmp_path):
    """Every page used to start from the dark dashboard look, a landing page too."""
    rules = prompts.build_subagent_system_prompt(tmp_path)
    for kind in ("Dashboard or data tool", "Report, brief or editorial page",
                 "Landing page, product page or website", "Never the dashboard look"):
        assert kind in rules, kind
    assert "- Dark theme: background" not in rules
    assert "customise background to #0d1117" not in rules
    assert "LAYOUT SAFETY: text never lands on other text" in rules
    assert "Page kind: dashboard | report | landing page" in prompts._TECH_SPEC_CONTENT
    assert "landing page, product page, website or editorial" in component_page.SYSTEM


def test_decks_get_transitions_and_visualization_ideas_that_run_in_the_preview():
    """Decks came out static. The kit names motion and charts that work with
    what the preview loads: CSS, SVG, canvas, Web Animations, View
    Transitions, ECharts and globe.gl."""
    for idea in ("view-transition-name", "clip-path", "perspective", "Kinetic type", "Builds:",
                 "universalTransition", "animationDelay", "endLabel", "sankey", "globe.gl",
                 "particle field"):
        assert idea in PRESENTATION_GUIDANCE, idea
    # Motion ends, respects reduced motion and prints still.
    assert "everything\n  shows in its final state at once" in PRESENTATION_GUIDANCE
    assert "pauses on hidden slides" in PRESENTATION_GUIDANCE
    # The fast path's rule against endless loops holds for decks too.
    assert "no endless loop unless the user\n  asks for motion" in PRESENTATION_GUIDANCE
    assert "animation ends in a still final frame that prints" in PRESENTATION_GUIDANCE
    # No library the preview blocks.
    for blocked in ("gsap", "three.js", "anime.js", "lottie", "d3-transition"):
        assert blocked not in PRESENTATION_GUIDANCE.lower(), blocked
