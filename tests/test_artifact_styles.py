"""The 85-style catalog, the brand and the style cards (ENG-5738)."""

from __future__ import annotations

import base64
import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from anton.core.artifacts.styles import brand as brand_mod
from anton.core.artifacts.styles import cards, catalog, render, select
from anton.core.artifacts.styles.select import MAX_SHORTLIST, PAGE_KINDS, page_kind_of, shortlist
from anton.core.artifacts.web_fonts import is_web_font_stylesheet
from anton.core.llm.prompt_builder import SESSION_CONTEXT_MARKER

# A token is about four characters of this prose; the budgets are the ticket's.
CHARS_PER_TOKEN = 4
# Source and trademark names never reach a prompt or a card (credits only).
BANNED = re.compile(
    r"\b(?:Windows|Microsoft|Macintosh|Mac OS|Apple|Amiga|Commodore|OS/2|NeXT\w*|Atari|Xerox|MS-DOS|Borland|"
    r"HyperCard|LCARS|Star Trek|Nosedive|Black Mirror|Spike Jonze|Minitel|Frutiger|Braun|Rams|Olivetti|"
    r"Material Design|Google|Android|Netflix)\b"
)
LOGO = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
BRAND = {
    "name": "Acme", "accent": "#0A7", "background_light": "#fbfbf8", "background_dark": "#101418",
    "font": "standard", "radius": 6, "logo_data_uri": LOGO, "guidelines": "Plain words. " * 400,
    "house_style": "", "allowed_styles": [],
}


def _tokens(text: str) -> int:
    return len(text) // CHARS_PER_TOKEN


# ── catalog ─────────────────────────────────────────────────────────────────

def test_the_catalog_has_85_styles_with_the_contract_summary():
    assert len(catalog.slugs()) == 85
    rows = catalog.summary()
    assert set(rows[0]) == {"slug", "name", "family", "tier", "page_kinds", "one_line"}
    assert {r["tier"] for r in rows} == {"auto", "asked"}
    assert catalog.is_slug("swiss") and not catalog.is_slug("nope") and not catalog.is_slug(None)
    for row in rows:
        assert set(row["page_kinds"]) <= set(PAGE_KINDS), row
        assert _tokens(row["one_line"]) <= 80, row["slug"]


@pytest.mark.parametrize(("slug", "name"), [
    ("windows95", "Teal Desktop"), ("macintosh", "One-Bit"), ("her", "Tender Machine"),
    ("braun", "Quiet Appliance"), ("swiss", "Swiss"),
])
def test_source_names_are_renamed(slug, name):
    assert catalog.get(slug)["name"] == name


def test_the_catalog_carries_its_licences_and_no_build_only_fields():
    data = json.loads(Path(catalog.__file__).with_name("catalog.json").read_text())
    assert "MIT" in data["credits"] and "Open Font License" in data["credits"]
    assert list(data["page_kinds"]) == list(PAGE_KINDS)
    for style in data["styles"]:
        assert not {"dna", "best_for", "credits"} & set(style), style["slug"]


def test_fonts_json_carries_only_the_weights_a_page_loads():
    from anton.core.artifacts import web_fonts

    loaded = set()
    for slug in catalog.slugs():
        for brand in (None, {"font": "mono"}):
            for tag in render.font_links(render._fonts(catalog.get(slug), brand)):
                loaded.add(re.search(r'href="([^"]+)"', tag).group(1))
    listed = {f.css for files in web_fonts._fonts().values() for f in files}
    assert loaded == listed


def _prose(text: str, slug: str) -> str:
    # The slug stays the source's (the contract's ids) and "Text Windows" is a
    # contract name; everything else is checked.
    return text.replace(f"`{slug}`", "").replace(f"{slug}:", "").replace(catalog.get(slug)["name"], "")


@pytest.mark.parametrize("slug", catalog.slugs())
def test_every_section_fits_its_budget_and_names_no_source(slug):
    for kind in PAGE_KINDS:
        section = render.render_style_section(slug, kind)
        assert section.startswith(render.STYLE_HEADER)
        assert _tokens(section) <= 1200, (slug, kind, _tokens(section))
        assert not BANNED.search(_prose(section, slug)), (slug, kind, BANNED.search(_prose(section, slug)))
    edit = render.render_edit_section(slug)
    assert _tokens(edit) <= 400 and not BANNED.search(_prose(edit, slug))
    assert not BANNED.search(_prose(catalog.get(slug)["one_line"], slug))


@pytest.mark.parametrize("slug", catalog.slugs())
def test_a_section_links_only_verified_font_stylesheets(slug):
    section = render.render_style_section(slug, "deck")
    for href in re.findall(r'<link rel="stylesheet" href="([^"]+)"', section):
        assert is_web_font_stylesheet(href), href
    for tag in re.findall(r"<link [^>]+>", section):
        assert 'integrity="sha384-' in tag and 'crossorigin="anonymous"' in tag, tag


@pytest.mark.parametrize(("text", "slug"), [
    ("make it bauhaus", "bauhaus"), ("in the Swiss style", "swiss"), ("restyle it as Neo-Brutalism", "brutal"),
    ("switch to Newspaper Editorial", "editorial"),
    ("a flat price", None), ("use flat colours", None), ("a report on churn", None),
    # Everyday words that are slugs or names: only a style request matches.
    ("put the totals in her report", None), ("draw the logo in aqua", None),
    ("in material colors", None), ("written in academic tone", None), ("make it her", None),
])
def test_a_style_asked_for_by_name(text, slug):
    assert catalog.named_in(text) == slug


# ── shortlist ───────────────────────────────────────────────────────────────

@pytest.mark.parametrize("kind", PAGE_KINDS)
def test_the_shortlist_is_deterministic_short_and_automatic(kind):
    first = shortlist(kind)
    assert first == shortlist(kind)
    assert 1 <= len(first) <= MAX_SHORTLIST
    assert all(catalog.get(s)["tier"] == "auto" for s in first)


def test_the_shortlist_keeps_to_the_allowed_styles_and_moves_off_recent_ones():
    assert shortlist("deck", allowed=["terminal", "swiss"]) in (["swiss", "terminal"], ["terminal", "swiss"])
    top = shortlist("deck")[0]
    assert shortlist("deck", recent=[top])[0] != top


@pytest.mark.parametrize(("text", "kind"), [
    ("Make a presentation about Q3", "deck"), ("a sales dashboard", "dashboard"),
    ("a landing page for our app", "landing"), ("a report on churn", "report"),
])
def test_the_page_kind_is_read_from_the_request(text, kind):
    assert page_kind_of(text) == kind


# ── brand ───────────────────────────────────────────────────────────────────

def test_the_brand_is_parsed_defensively():
    parsed = brand_mod.parse_brand({**BRAND, "accent": "teal", "radius": "6", "font": "comic",
                                    "house_style": "nope", "allowed_styles": ["swiss", 3, "nope"], "extra": 1})
    assert parsed["name"] == "Acme" and "accent" not in parsed and "font" not in parsed
    assert parsed["allowed_styles"] == ["swiss"] and "house_style" not in parsed
    assert len(parsed["guidelines"]) <= 2000
    assert brand_mod.parse_brand({"accent": "#00AA77"}) == {"accent": "#00aa77"}
    for junk in (None, "x", [], {}, {"accent": 3}, {"logo_data_uri": "data:text/html;base64,PGI+"}):
        assert brand_mod.parse_brand(junk) is None, junk
    # Stored settings can disagree: a house style the allowed list leaves out is unset.
    assert "house_style" not in brand_mod.parse_brand({"house_style": "terminal", "allowed_styles": ["swiss"]})
    assert brand_mod.parse_brand({"house_style": "swiss", "allowed_styles": ["swiss"]})["house_style"] == "swiss"


def test_brand_tokens_win_and_the_block_fits():
    parsed = brand_mod.parse_brand(BRAND)
    values = render.tokens(catalog.get("swiss"), parsed)
    assert values["accent"] == "#00aa77" and values["bg"] == "#fbfbf8"
    block = render.render_brand_block(parsed, logo="brand-logo.png")
    # The guidelines whole (parse_brand caps them at 2000 characters), and the rest in about 150 tokens.
    assert parsed["guidelines"] in block
    assert _tokens(block.replace(parsed["guidelines"], "")) <= 150
    assert "brand-logo.png" in block and "base64" not in block  # referenced, never inlined


# ── cards ───────────────────────────────────────────────────────────────────

def test_every_style_has_its_card_previews_thumbnails_and_fonts():
    for slug in catalog.slugs():
        card = catalog.get(slug)["card"]
        assert set(card["previews"]) == {"pulse", "daily"}
        for name in card["previews"].values():
            assert 0 < (cards._PREVIEWS_DIR / name).stat().st_size <= 25 * 1024, name
            assert 0 < (cards._THUMBS_DIR / name).stat().st_size <= 6 * 1024, name
        for name in (card["font"], card["body_font"]):
            assert not name or (cards._FONTS_DIR / name).is_file(), name


def test_every_style_has_mood_words_from_a_small_vocabulary():
    vocabulary = {mood for slug in catalog.slugs() for mood in catalog.get(slug)["moods"]}
    assert 15 <= len(vocabulary) <= 20
    for slug in catalog.slugs():
        moods = catalog.get(slug)["moods"]
        assert len(moods) >= 2 and len(set(moods)) == len(moods), slug
    assert {"luxury", "elegant"} <= set(catalog.get("luxury-editorial")["moods"])
    assert "dark" in catalog.get("terminal")["moods"]


def test_a_query_matches_word_prefixes_and_ranks_the_shortlist():
    style = catalog.get("luxury-editorial")
    assert select.query_score(style, "LUX") == 3  # a word of the name
    assert select.query_score(style, "luxury elegant") > select.query_score(style, "elegant")
    assert select.query_score(style, "luxury zzz") == 0
    assert shortlist("report", query="luxury")[0] == "luxury-editorial"
    # The ranking: the shortlist first, then every other style by the same score, never by name.
    order = select.ranking("deck")
    assert order[:MAX_SHORTLIST] == shortlist("deck") and sorted(order) == sorted(catalog.slugs())
    assert order != sorted(order)


@pytest.mark.parametrize("kind", PAGE_KINDS)
def test_the_cards_are_offline_within_budget_and_self_describing(kind):
    order = select.ranking(kind)
    html, state = cards.build_page(order, page_kind=kind, title="Q3 </script> results",
                                   brand=brand_mod.parse_brand(BRAND))
    assert len(html.encode()) <= cards.PAGE_MAX_BYTES
    # Widgets on the web share the shell's policy, which allows jsDelivr: the
    # cards keep off the network themselves, pictures, fonts and logo as data: URIs.
    assert not re.search(r"https?://", html)
    # Three large previews and a thumbnail for every other style, of this page kind only.
    assert html.count("data:image/webp;base64,") == len(order)
    assert "</script> results" not in html
    top = order[:cards.TOP_PICKS]
    assert state == {"title": "Q3 </script> results",
                     "options": [{"slug": s, "name": catalog.get(s)["name"]} for s in top],
                     "chosen": None, "dont_ask_again": None}
    # "Use this style" and "Just pick for me" submit through `send`; a search with no
    # result asks for styles like its words. Browsing stays in the page.
    assert html.count("api.submit(") == 2
    assert 'send("Use " + BY[slug].name)' in html and 'send("Just pick for me")' in html
    assert 'message += " — don\'t ask again (" + AGAIN[state.dont_ask_again] + ")"' in html
    assert 'api.submit(state, "Show me styles like \\"" + $("q").value.trim() + "\\"")' in html
    assert "More styles" not in html and "Show me more" not in html
    assert ">Browse other styles</button>" in html
    # Transparent over the chat; overflow hidden so the host's frame can shrink back.
    assert "html, body { background: transparent; overflow: hidden; }" in html
    assert '<div class="ruler" aria-hidden="true"></div>' in html  # the page's height, for that measure


def test_the_cards_drop_a_logo_that_would_break_the_budget():
    logo = "data:image/png;base64," + base64.b64encode(b"\x89PNG\r\n\x1a\n" + bytes(150_000)).decode()
    html, state = cards.build_page(select.ranking("report"), page_kind="report", brand={"logo_data_uri": logo})
    assert len(html.encode()) <= cards.PAGE_MAX_BYTES and "data:image/png" not in html
    small = "data:image/png;base64," + base64.b64encode(b"\x89PNG\r\n\x1a\n" + bytes(200)).decode()
    html, _ = cards.build_page(select.ranking("tool"), page_kind="tool", brand={"logo_data_uri": small})
    assert small in html


def _submission(state: dict, message: str = "Use Swiss", slug: str = "style-options-a1b2c3d4") -> str:
    return f"{message}\n\n(About the artifact `{slug}`.)\n\n```json\n{json.dumps(state, indent=2)}\n```"


def test_a_cards_submit_is_parsed_and_others_are_not():
    state = {"title": "", "options": [], "chosen": "swiss", "dont_ask_again": "project"}
    assert cards.parse_submission(_submission(state)) == state
    assert cards.parse_submission(_submission(state, slug="sales-a1b2c3d4")) is None
    assert cards.parse_submission("Use Swiss") is None


def _cortex(rules: str = ""):
    encoded = []

    async def encode(engrams):
        encoded.extend(engrams)

    hc = SimpleNamespace(recall_rules=lambda: rules)
    return SimpleNamespace(global_hc=hc, project_hc=SimpleNamespace(recall_rules=lambda: ""), mode="autopilot",
                           encode=encode), encoded


async def test_dont_ask_again_is_remembered_in_code_and_stops_the_cards():
    import asyncio

    from anton.core.tools.show_style_options import cards_off, remember_choice

    cortex, encoded = _cortex()
    tasks = []
    session = SimpleNamespace(_cortex=cortex, _track_memory_write=tasks.append)
    state = {"title": "", "options": [], "chosen": None, "dont_ask_again": "global"}
    assert await remember_choice(session, _submission(state, "Just pick for me — don't ask again (everywhere)"))
    await asyncio.gather(*tasks)
    assert [(e.text, e.kind, e.scope) for e in encoded] == [(cards.DONT_ASK_TEXT, "never", "global")]
    assert not await remember_choice(session, _submission({**state, "dont_ask_again": None}))
    assert not cards_off(session)
    assert cards_off(SimpleNamespace(_cortex=_cortex(f"- never: {cards.DONT_ASK_TEXT}")[0]))


async def test_show_style_options_writes_a_widget_with_its_state(tmp_path, monkeypatch):
    from anton.core.artifacts.store import ArtifactStore
    from anton.core.tools import show_style_options as tool
    from anton.core.tools import tool_handlers

    store = ArtifactStore(tmp_path)
    monkeypatch.setattr(tool_handlers, "resolve_artifact_store", lambda session: store)
    monkeypatch.setattr(tool_handlers, "_track_artifact", lambda *a, **k: None)
    session = SimpleNamespace(_cortex=None, _brand=None, _scratchpads=None)

    first = await tool.handle_show_style_options(session, {"request": "a pitch deck for investors"})
    assert first.ok and first.content.count("\n") == 0
    slug = re.search(r"`(style-options-[^`]+)`", first.content).group(1)
    meta = store.read_metadata(slug)
    assert meta.display == "widget" and meta.primary == "index.html"
    # The top picks in the state; every other style is in the page, to browse.
    shown = json.loads((store.folder_for(slug) / "state.json").read_text())["options"]
    assert [o["slug"] for o in shown] == select.shortlist("deck")[:cards.TOP_PICKS]
    # "Show me styles like ..." comes back as `query`, which ranks a fresh widget.
    liked = await tool.handle_show_style_options(session, {"request": "a report", "query": "luxury"})
    other = re.search(r"`(style-options-[^`]+)`", liked.content).group(1)
    assert other != slug
    shown = json.loads((store.folder_for(other) / "state.json").read_text())["options"]
    assert shown[0]["slug"] == "luxury-editorial"

    off = SimpleNamespace(_cortex=_cortex(cards.DONT_ASK_TEXT)[0], _brand=None, _scratchpads=None)
    assert "not to be shown" in (await tool.handle_show_style_options(off, {"request": "a deck"})).content


def test_the_tool_description_is_short():
    from anton.core.tools.show_style_options import SHOW_STYLE_OPTIONS_TOOL

    assert _tokens(SHOW_STYLE_OPTIONS_TOOL.description) <= 80


# ── builders ────────────────────────────────────────────────────────────────

def _state(tmp_path: Path, request: str, *, brand=None, style: str = ""):
    from anton.core.tools.generate_artifact.state import GenState

    session = SimpleNamespace(_brand=brand, history=[])
    return GenState(session=session, artifact_type="html-app", artifact_path=tmp_path, slug="page",
                    user_request=request, catalog_style_requested=style)


def test_settle_and_choose_pick_one_style(tmp_path, monkeypatch):
    from anton.core.tools import tool_handlers
    from anton.core.tools.generate_artifact import design

    monkeypatch.setattr(tool_handlers, "resolve_artifact_store", lambda session: None)
    state = _state(tmp_path, "Make a presentation about Q3")
    design.settle(state)
    choices = state.catalog_style_choices
    assert state.catalog_style_kind == "deck" and not state.catalog_style and len(choices) >= 3
    assert "`Style: <slug>`" in design.spec_instruction(state)
    # The kind the request's words gave stays; the spec's style is taken.
    design.choose(state, f"## Design\nPage kind: report\nStyle: {choices[2]}\n")
    assert state.catalog_style == choices[2] and state.catalog_style_kind == "deck"

    # Without a kind in the words, the spec's line decides it.
    open_kind = _state(tmp_path, "something for the Q3 numbers")
    design.settle(open_kind)
    assert open_kind.catalog_style_kind == ""
    design.choose(open_kind, "## Design\nPage kind: event\n")
    assert open_kind.catalog_style_kind == "event" and open_kind.catalog_style == open_kind.catalog_style_choices[0]

    # An automatic pick is not the user's: a second settle (the fast path's
    # fallback to the pipeline) shortlists again.
    open_kind.catalog_style_choices = []
    design.settle(open_kind)
    assert not open_kind.catalog_style and open_kind.catalog_style_choices

    named = _state(tmp_path, "a deck in the Swiss style")
    design.settle(named)
    assert named.catalog_style == "swiss" and "already chosen" in design.spec_instruction(named)

    house = _state(tmp_path, "a report", brand=brand_mod.parse_brand({"house_style": "editorial"}))
    design.settle(house)
    assert house.catalog_style == "editorial"

    refused = _state(tmp_path, "a report", style="terminal",
                     brand=brand_mod.parse_brand({"allowed_styles": ["swiss", "editorial"]}))
    design.settle(refused)
    assert refused.catalog_style in ("", "swiss", "editorial") and "terminal" not in refused.catalog_style_choices


def test_the_logo_is_staged_beside_others_and_cleaned_up(tmp_path, monkeypatch):
    from anton.core.tools import tool_handlers
    from anton.core.tools.generate_artifact import design

    monkeypatch.setattr(tool_handlers, "resolve_artifact_store", lambda session: None)
    (tmp_path / "brand-logo.png").write_bytes(b"someone else's file")
    state = _state(tmp_path, "a report", brand=brand_mod.parse_brand(BRAND))
    design.stage_logo(state)
    assert [a.staged for a in state.brand_assets] == ["brand-logo-2.png"] == state.brand_created
    assert not state.style_assets and not state.style_created
    design.cleanup(state, failed=False)  # a single-file page has it embedded
    assert not (tmp_path / "brand-logo-2.png").exists() and (tmp_path / "brand-logo.png").exists()

    app = _state(tmp_path, "an app", brand=brand_mod.parse_brand(BRAND))
    app.is_fullstack = True
    design.stage_logo(app)
    assert app.brand_created == ["static/brand-logo.png"]
    design.cleanup(app, failed=False)
    assert (tmp_path / "static/brand-logo.png").exists()
    design.cleanup(app, failed=True)
    assert not (tmp_path / "static/brand-logo.png").exists()


def test_mark_records_and_clears_the_style(tmp_path, monkeypatch):
    from anton.core.artifacts.store import ArtifactStore
    from anton.core.tools import tool_handlers
    from anton.core.tools.generate_artifact import design

    store = ArtifactStore(tmp_path)
    monkeypatch.setattr(tool_handlers, "resolve_artifact_store", lambda session: store)
    slug = store.create(name="Q3", description="d", type="html-app").slug
    state = _state(store.folder_for(slug), "a report")
    state.slug, state.catalog_style = slug, "swiss"
    design.mark(state)
    assert store.read_metadata(slug).style == "swiss"
    state.catalog_style = ""  # a component page
    design.mark(state)
    assert store.read_metadata(slug).style is None


@pytest.mark.parametrize("fullstack", [False, True])
def test_each_builder_prompt_has_one_style_section_after_an_identical_static_prefix(tmp_path, fullstack):
    from anton.core.tools.generate_artifact import design, prompts

    build = prompts.build_frontend_system_prompt if fullstack else prompts.build_subagent_system_prompt
    rendered = []
    for slug, brand in (("swiss", None), ("terminal", brand_mod.parse_brand(BRAND))):
        state = _state(tmp_path, "a report", brand=brand)
        state.catalog_style, state.catalog_style_kind = slug, "report"
        system = build(tmp_path, design=design.system_section(state))
        assert system.count(render.STYLE_HEADER) == 1
        assert system.count(render.BRAND_HEADER) == (1 if brand else 0)
        assert system.count(SESSION_CONTEXT_MARKER) == 1
        rendered.append(system)
    assert rendered[0].split(SESSION_CONTEXT_MARKER)[0] == rendered[1].split(SESSION_CONTEXT_MARKER)[0]


def test_the_editor_gets_the_pages_style_or_the_restyle_target():
    meta = {"style": "swiss", "presentation": True, "name": "Q3"}
    keep, restyled = render.render_for_edit(meta, "make the title bigger")
    assert restyled is None and keep.startswith(render.STYLE_HEADER + "Swiss")
    move, restyled = render.render_for_edit(meta, "make it Bauhaus")
    assert restyled == "bauhaus" and "RESTYLE" in move
    fixed, restyled = render.render_for_edit(meta, "make it Bauhaus", brand={"allowed_styles": ["swiss"]})
    assert restyled is None
    # Only a style request restyles: words in passing do not.
    assert render.render_for_edit(meta, "add a note in her words")[1] is None
    assert render.render_for_edit({}, "fix the typo") == ("", None)


@pytest.mark.parametrize("scope", ["project", "global"])
@pytest.mark.parametrize("with_files", [False, True])
async def test_style_card_memory_uses_only_the_original_request(tmp_path, scope, with_files):
    from anton.cloud_turn.session import build_turn_content
    from anton.core.llm.provider import StreamComplete
    from anton.core.memory.cortex import Cortex
    from anton.core.memory.hippocampus import Hippocampus
    from anton.core.session import ChatSession, ChatSessionConfig
    from tests.conftest import make_mock_llm
    from tests.test_streaming_exec_artifact_lint import _FakeAsyncIter, _text_response

    llm = make_mock_llm()
    llm.plan_stream = lambda **kw: _FakeAsyncIter([StreamComplete(response=_text_response("Done"))])
    cortex = Cortex(Hippocampus(tmp_path / "global"), Hippocampus(tmp_path / "project"))
    session = ChatSession(ChatSessionConfig(llm_client=llm, cortex=cortex, background_memory=False))
    target = {"title": "", "options": [], "chosen": "swiss", "dont_ask_again": scope}
    if with_files:
        files = tmp_path / "project-files"
        files.mkdir()
        (files / _submission({**target, "dont_ask_again": "global"})).write_text("a file")
    try:
        for message in ("Show me cards", _submission(target)):
            content = build_turn_content(tmp_path, message)
            async for _ in session.turn_stream(content, request_text=message):
                pass
            await session.settle_memory_writes()
            saved = [(name, e.text) for name, store in (("global", cortex.global_hc), ("project", cortex.project_hc))
                     for e in store.get_rules()]
            assert saved == ([(scope, cards.DONT_ASK_TEXT)] if message != "Show me cards" else [])
    finally:
        await session.close()
