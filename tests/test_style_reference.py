"""A website's look for a page to follow (ENG-5524): capture, hand-off, check.

The capture reads the site's code over plain HTTP, with or without the shared
browser; these cases cover that path end to end against a local server, its
limits and sanitising, the JS-shell case, what the builder is told with and
without a screenshot, staging into single- and multi-file pages, and the
comparison step that is skipped without screenshots.
"""

from __future__ import annotations

import base64
import http.server
import json
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from anton.core.artifacts import style_reference as sr
from anton.core.tools.generate_artifact import attachments, orchestrator, style
from anton.core.tools.generate_artifact.state import GenState

WOFF2 = b"wOF2" + b"\x00" * 60
PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 40

SITE_HTML = """<!doctype html><html class="__font_vars"><head><title>Acme</title>
<meta name="theme-color" content="#4a9fb0">
<link rel="stylesheet" href="/main.css?v=secret-token">
<link rel="stylesheet" href="/print.css" media="print">
<style>.hero{background-image:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 4 4'%3E%3Cpath d='M0 0L4 4'/%3E%3C/svg%3E")}</style>
</head><body>
<header><a href="/"><svg class="logo" viewBox="0 0 10 10" onload="steal()"><script>alert(1)</script><path d="M0 0h10v10z"/></svg></a>
<nav><a class="nav-link" href="/pricing?ref=abc">Pricing</a></nav></header>
<section class="hero"><h1 class="title md:text-7xl">Frontier agents.</h1>
<p class="lead">Any model. Smaller bill.</p><a class="btn btn-primary" href="/signup">Create free account</a>
<img src="/shot.png" alt="product"><canvas id="pattern"></canvas></section>
<script src="/app.js"></script>
<script src="https://cdn.example.net/lib.js"></script>
</body></html>"""

MAIN_CSS = """
@import url("/extra.css");
:root { --brand: #4a9fb0; --ink: #0b1f24; --font-display: "Acme Grotesk", system-ui; --unused-var: 1px }
@font-face { font-family: "Acme Grotesk"; src: url(/fonts/acme-cyr.woff2) format("woff2"); font-weight: 700; unicode-range: U+0400-045F }
@font-face { font-family: "Acme Grotesk"; src: url(/fonts/acme.woff2) format("woff2"), url(/fonts/acme.ttf) format("truetype"); font-weight: 700; unicode-range: U+0000-00FF }
@font-face { font-family: "Unused Serif"; src: url(/fonts/unused.woff2) format("woff2") }
@font-face { font-family: "Only TTF"; src: url(/fonts/only.ttf) format("truetype") }
body { font-family: var(--font-display); color: var(--ink); background: var(--brand) }
.title { font-weight: 700; letter-spacing: -0.04em }
.md\\:text-7xl { font-size: 4.5rem }
.btn-primary { background: #fff; color: var(--ink); border-radius: 10px }
.never-used { color: red }
@media (max-width: 600px) { .title { font-size: 2rem } }
@keyframes spin { from { transform: rotate(0) } }
"""

EXTRA_CSS = ".lead { font-size: 22px; line-height: 1.4 }"
APP_JS = "function draw(){var c=document.getElementById('pattern');var x=c.getContext('2d');x.fillText('>',0,0)}"


class _Site(http.server.BaseHTTPRequestHandler):
    routes: dict[str, tuple[str, bytes]] = {}

    def do_GET(self):  # noqa: N802
        path = self.path.split("?")[0]
        if path == "/redirect":
            self.send_response(302)
            self.send_header("Location", "/")
            self.end_headers()
            return
        found = self.routes.get(path)
        if found is None:
            self.send_response(404)
            self.end_headers()
            return
        ctype, body = found
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture
def site(monkeypatch):
    """A local site, reachable because the private-address guard is told so,
    as a self-hosted deployment does (ANTON_ALLOW_PRIVATE_FETCH=1)."""
    monkeypatch.setenv("ANTON_ALLOW_PRIVATE_FETCH", "1")
    routes = {
        "/": ("text/html; charset=utf-8", SITE_HTML.encode()),
        "/main.css": ("text/css", MAIN_CSS.encode()),
        "/extra.css": ("text/css", EXTRA_CSS.encode()),
        "/print.css": ("text/css", b".title{color:black}"),
        "/fonts/acme.woff2": ("font/woff2", WOFF2),
        "/fonts/acme-cyr.woff2": ("font/woff2", WOFF2 + b"cyr"),
        "/fonts/unused.woff2": ("font/woff2", WOFF2),
        "/shot.png": ("image/png", PNG),
        "/app.js": ("text/javascript", APP_JS.encode()),
    }
    handler = type("Site", (_Site,), {"routes": routes})
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield SimpleNamespace(url=f"http://127.0.0.1:{server.server_port}/", routes=routes)
    finally:
        server.shutdown()


# ── the capture over plain HTTP (no browser) ────────────────────────────


async def test_capture_reads_the_site_over_http(site, tmp_path):
    ref = await sr.capture(site.url, tmp_path, ref_id="style-x")

    assert ref.method == "http"
    assert ref.title == "Acme" and ref.theme_color == "#4a9fb0"
    # The hero's markup, without its scripts, handlers or query strings.
    assert "Frontier agents." in ref.hero_html and "<script" not in ref.hero_html
    assert "<canvas" in ref.hero_html
    assert "Pricing" in ref.header_html and "ref=abc" not in ref.header_html
    # The rules that style that markup, the @import's too; nothing unused, no print sheet, no keyframes.
    assert ".title {" in ref.css_digest and ".md\\:text-7xl" in ref.css_digest
    assert ".btn-primary" in ref.css_digest and ".lead" in ref.css_digest and "body {" in ref.css_digest
    assert ".never-used" not in ref.css_digest and "color:black" not in ref.css_digest
    assert "@keyframes" not in ref.css_digest
    assert "--brand: #4a9fb0;" in ref.variables and "--font-display" in ref.variables
    # The Latin woff2 face of the family the markup uses; the unused and TTF-only families not.
    assert [(f.family, f.weight) for f in ref.font_faces] == [("Acme Grotesk", "700")]
    roles = sorted(a.role for a in ref.assets)
    assert roles == ["background", "font", "image", "logo"]
    font = next(a for a in ref.assets if a.role == "font")
    assert (tmp_path / font.name).read_bytes() == WOFF2  # the Latin file, not the Cyrillic one
    logo = (tmp_path / next(a.name for a in ref.assets if a.role == "logo")).read_text()
    assert "viewBox" in logo and "<script" not in logo and "onload" not in logo
    background = (tmp_path / next(a.name for a in ref.assets if a.role == "background")).read_text()
    assert "<path" in background and background.startswith("<svg")
    # The canvas drawing, from the site's own script, as text: never as a file.
    assert "getContext" in ref.pattern_code
    assert not any(a.name.endswith(".js") for a in ref.assets)
    assert not list(tmp_path.glob("*.js"))
    # What it could not get, said plainly.
    assert any("no screenshot" in g for g in ref.gaps)
    assert any("inferred from the site's CSS" in g for g in ref.gaps)
    saved = json.loads((tmp_path / "style.json").read_text())
    assert saved["method"] == "http" and saved["gaps"] and saved["js_shell"] is False


async def test_a_browser_screenshot_makes_the_method_browser(site, tmp_path):
    ref = await sr.capture(site.url, tmp_path, ref_id="s", screenshot=(PNG, "image/png", "browser"))
    assert ref.method == "browser" and ref.screenshot == "reference-screenshot.png"
    assert not any("no screenshot" in g for g in ref.gaps)
    # An attached screenshot is a screenshot, but not the browser's.
    other = tmp_path / "other"
    other.mkdir()
    ref = await sr.capture(site.url, other, ref_id="t", screenshot=(PNG, "image/png"))
    assert ref.method == "http" and ref.screenshot


async def test_a_js_shell_is_reported_not_guessed(site, tmp_path):
    site.routes["/"] = ("text/html", b'<html><head><script src="/app.js"></script></head><body><div id="root"></div></body></html>')
    ref = await sr.capture(site.url, tmp_path, ref_id="shell")
    assert ref.js_shell is True
    assert any("near-empty shell" in g for g in ref.gaps)
    text = sr.summary_for_agent(ref)
    assert "Do NOT build from a guess" in text and "browser on" in text


def test_is_js_shell_only_for_empty_script_pages():
    assert sr.is_js_shell(sr.parse_html('<body><div id="app"></div><script src="a.js"></script></body>'))
    assert not sr.is_js_shell(sr.parse_html("<body><h1>Hi</h1><script></script></body>"))
    assert not sr.is_js_shell(sr.parse_html("<body><p>" + "words " * 60 + "</p><script></script></body>"))
    assert not sr.is_js_shell(sr.parse_html('<body><div id="app"></div></body>'))


async def test_a_private_address_is_refused_without_the_override(tmp_path, monkeypatch):
    monkeypatch.delenv("ANTON_ALLOW_PRIVATE_FETCH", raising=False)
    with pytest.raises(sr.CaptureError, match="private or reserved"):
        await sr.capture("http://127.0.0.1:9/", tmp_path, ref_id="x")
    with pytest.raises(sr.CaptureError):
        await sr.capture("file:///etc/passwd", tmp_path, ref_id="x")


async def test_files_over_the_limits_are_left_out(site, tmp_path, monkeypatch):
    monkeypatch.setattr(sr, "MAX_FONT_BYTES", 10)
    site.routes["/shot.png"] = ("image/png", b"not really a png")
    ref = await sr.capture(site.url, tmp_path, ref_id="x")
    assert not ref.font_faces
    assert not any(a.role == "image" for a in ref.assets)  # checked by its bytes, not its name
    assert any("larger than" in g for g in ref.gaps)
    assert any("not a font or image" in g for g in ref.gaps)


async def test_a_page_larger_than_the_limit_is_refused(site, tmp_path, monkeypatch):
    monkeypatch.setattr(sr, "MAX_PAGE_BYTES", 100)
    with pytest.raises(sr.CaptureError, match="larger than"):
        await sr.capture(site.url, tmp_path, ref_id="x")


async def test_redirects_are_followed_and_checked(site, tmp_path):
    ref = await sr.capture(site.url + "redirect", tmp_path, ref_id="x")
    assert ref.url.endswith("/") and "Frontier" in ref.hero_html


# ── parsing pieces ──────────────────────────────────────────────────────


def test_svg_is_saved_without_scripts_and_keeps_its_case():
    cleaned = sr.sanitize_svg_bytes(
        b'<svg viewBox="0 0 1 1" onload="x()"><script>1</script><foreignObject><b>x</b></foreignObject>'
        b'<a href="javascript:alert(1)"><linearGradient gradientUnits="userSpaceOnUse"/></a></svg>'
    ).decode()
    assert "viewBox=" in cleaned and "linearGradient" in cleaned and "gradientUnits" in cleaned
    for bad in ("script", "onload", "foreignObject", "javascript"):
        assert bad not in cleaned
    assert sr.sanitize_svg_bytes(b'<!DOCTYPE svg [<!ENTITY a "b">]><svg/>') is None
    assert sr.sanitize_svg_bytes(b"\x89PNG") is None


def test_sniff_goes_by_bytes():
    assert sr.sniff(WOFF2) == ".woff2"
    assert sr.sniff(b"wOFF....") == ".woff"
    assert sr.sniff(PNG) == ".png"
    assert sr.sniff(b"\xff\xd8\xff\xe0") == ".jpg"
    assert sr.sniff(b"<svg></svg>") == ".svg"
    assert sr.sniff(b"<html>") is None
    assert sr.sniff(b"\x00\x01\x00\x00") is None  # a TTF: no bundle may hold it


def test_hero_falls_back_to_the_headings_block():
    root = sr.parse_html("<body><main><div class='x'><div><h1>Hi</h1></div></div><div>other</div></main></body>")
    hero = sr.find_hero(root)
    assert hero.tag == "div" and hero.attrs.get("class") == "x"


def test_long_drawings_are_summarised_in_the_markup():
    path = "M0 0 " * 500
    root = sr.parse_html(f'<section><h1>T</h1><svg viewBox="0 0 1 1"><path d="{path}"/></svg></section>')
    text = sr.serialize(root.find("section"), limit=5000)
    assert "drawing omitted" in text and path not in text


# ── what the builder reads ──────────────────────────────────────────────


def _ref(tmp_path: Path, *, screenshot: bool) -> sr.StyleReference:
    (tmp_path / "font-acme-700.woff2").write_bytes(WOFF2)
    (tmp_path / "logo.svg").write_text('<svg xmlns="http://www.w3.org/2000/svg"></svg>')
    ref = sr.StyleReference(
        id="style-acme", url="https://acme.test/", folder=str(tmp_path), method="http",
        hero_html="<section><h1>T</h1></section>", css_digest=".title { font-weight: 700 }",
        variables=":root {\n  --brand: #4a9fb0;\n}",
        font_faces=[sr.FontFace(family="Acme Grotesk", weight="700", style="normal", asset="font-acme-700.woff2")],
        assets=[
            sr.StyleAsset(name="font-acme-700.woff2", role="font", source="https://acme.test/f.woff2", size=64),
            sr.StyleAsset(name="logo.svg", role="logo", source="https://acme.test/", size=40),
        ],
        gaps=["styles are inferred from the site's CSS, not computed by a browser"],
    )
    if screenshot:
        (tmp_path / "reference-screenshot.png").write_bytes(PNG)
        ref.screenshot, ref.screenshot_media_type = "reference-screenshot.png", "image/png"
    return ref


def test_the_builder_section_with_and_without_a_screenshot(tmp_path):
    ref = _ref(tmp_path, screenshot=False)
    staged = {"font-acme-700.woff2": "assets/font-acme-700.woff2", "logo.svg": "assets/logo.svg"}
    text = sr.render_for_generation(ref, staged, screenshot_attached=False)
    assert text.startswith("## Style reference (the user asked for the look of https://acme.test/)")
    assert "There is no screenshot of the site: rely on the values" in text
    assert '@font-face { font-family: "Acme Grotesk"; src: url("assets/font-acme-700.woff2") format("woff2")' in text
    assert "`assets/logo.svg`: logo" in text and "--brand: #4a9fb0;" in text and ".title {" in text
    assert "Gaps in this capture" in text
    with_shot = sr.render_for_generation(ref, staged, screenshot_attached=True)
    assert "A screenshot of the site follows" in with_shot and "There is no screenshot" not in with_shot
    # A file that did not reach the page's folder is never offered.
    partial = sr.render_for_generation(ref, {"logo.svg": "assets/logo.svg"}, screenshot_attached=False)
    assert "@font-face" not in partial and "Not in the page's folder (do not reference): font" in partial


def test_the_gathering_note_settles_the_design(tmp_path):
    note = sr.render_for_gathering(_ref(tmp_path, screenshot=False))
    assert "do not choose another design direction" in note


def test_the_agent_hears_about_the_missing_screenshot_and_licensing(tmp_path):
    text = sr.summary_for_agent(_ref(tmp_path, screenshot=False), editor=True)
    assert "`style-acme`" in text and "(method: http)" in text
    assert "`edit_artifact`" in text and "not compared with the site afterwards" in text
    assert "licensed" in text
    assert "`edit_artifact`" not in sr.summary_for_agent(_ref(tmp_path, screenshot=True), editor=False)


def test_the_session_registry_keeps_a_few_and_cleans_up(tmp_path, monkeypatch):
    session = SimpleNamespace()
    folders = []
    for n in range(sr.MAX_REFERENCES + 2):
        folder = tmp_path / f"r{n}"
        folder.mkdir()
        folders.append(folder)
        ref_id = sr.next_id(session, "https://www.acme.test/x")
        sr.register(session, sr.StyleReference(id=ref_id, url="u", folder=str(folder), method="http"))
    assert sr.lookup(session, "style-acme-test") is None  # the oldest is gone, with its folder
    assert not folders[0].exists()
    assert sr.lookup(session, f"style-acme-test-{sr.MAX_REFERENCES + 2}") is not None
    assert sr.lookup(session, "../../etc") is None and sr.lookup(session, None) is None


# ── into the page's folder ──────────────────────────────────────────────


def test_multi_file_pages_get_the_files_in_assets(tmp_path):
    (tmp_path / "ref").mkdir()
    ref = _ref(tmp_path / "ref", screenshot=True)
    art = tmp_path / "art"
    art.mkdir()
    result = attachments.stage_style_assets(ref, art, into_assets=True)
    assert result.paths == {"font-acme-700.woff2": "assets/font-acme-700.woff2", "logo.svg": "assets/logo.svg"}
    assert sorted(result.created) == ["assets/font-acme-700.woff2", "assets/logo.svg"]
    assert (art / "assets/font-acme-700.woff2").read_bytes() == WOFF2
    assert not (art / "assets/reference-screenshot.png").exists()  # the screenshot is for the builder only
    # Staged again (a retry): the same files are reused, none created.
    again = attachments.stage_style_assets(ref, art, into_assets=True)
    assert again.paths == result.paths and again.created == []
    attachments.remove_created(art, result.created)
    assert not (art / "assets/logo.svg").exists()


def test_single_file_pages_embed_the_files(tmp_path):
    (tmp_path / "ref").mkdir()
    ref = _ref(tmp_path / "ref", screenshot=False)
    art = tmp_path / "art"
    art.mkdir()
    (art / "style-logo.svg").write_text("the user's own file")
    result = attachments.stage_style_assets(ref, art, into_assets=False)
    assert result.paths["font-acme-700.woff2"] == "style-font-acme-700.woff2"
    assert result.paths["logo.svg"] == "style-logo-2.svg"  # never over a file already there
    html = sr.font_face_css(ref, result.paths) + '<img src="style-logo-2.svg">'
    embedded = attachments.embed_assets(html, result.staged, art, cell_sandbox=None)
    assert "url(\"data:font/woff2;base64," in embedded and 'src="data:image/svg+xml;base64,' in embedded
    assert base64.b64encode(WOFF2).decode() in embedded


def test_staging_refuses_a_link_in_the_reference_folder(tmp_path):
    (tmp_path / "ref").mkdir()
    ref = _ref(tmp_path / "ref", screenshot=False)
    secret = tmp_path / "secret.woff2"
    secret.write_bytes(b"wOF2 secret")
    (tmp_path / "ref" / "font-acme-700.woff2").unlink()
    (tmp_path / "ref" / "font-acme-700.woff2").symlink_to(secret)
    art = tmp_path / "art"
    art.mkdir()
    result = attachments.stage_style_assets(ref, art, into_assets=True)
    assert "font-acme-700.woff2" not in result.paths
    assert any("could not be read" in s for s in result.skipped)


# ── in the build ────────────────────────────────────────────────────────


def _session(multi_file: bool) -> AsyncMock:
    session = AsyncMock()
    session._scratchpads.cell_sandbox = None
    session._scratchpads.seatbelt_sandbox = None
    session._settings = SimpleNamespace(multi_file_artifacts=multi_file)
    return session


def _state(tmp_path: Path, ref, *, multi_file: bool = True) -> GenState:
    art = tmp_path / "art"
    art.mkdir(exist_ok=True)
    return GenState(
        session=_session(multi_file), artifact_type="html-app", artifact_path=art, slug="a", brief="b",
        is_fullstack=False, user_request="a slide like acme.test", agent_understanding="u", style_reference=ref,
    )


def test_the_build_stages_once_and_tells_the_builder(tmp_path, monkeypatch):
    (tmp_path / "ref").mkdir()
    ref = _ref(tmp_path / "ref", screenshot=True)
    st = _state(tmp_path, ref)
    monkeypatch.setattr(style, "_screenshots_ok", lambda state: True)
    style.stage(st)
    style.stage(st)
    assert st.style_staged["logo.svg"] == "assets/logo.svg"
    assert "assets/logo.svg" in st.files_written
    context = orchestrator._spec_context(st)
    assert "## Style reference" in context and "`assets/logo.svg`" in context
    kickoff = style.with_kickoff_image(st, "build it")
    assert isinstance(kickoff, list) and kickoff[-1]["type"] == "image"
    # A builder model that refused images gets the words only.
    monkeypatch.setattr(style, "_screenshots_ok", lambda state: False)
    assert style.with_kickoff_image(st, "build it") == "build it"
    assert "There is no screenshot of the site" in orchestrator._spec_context(st)


async def test_no_screenshot_means_no_comparison(tmp_path, monkeypatch):
    (tmp_path / "ref").mkdir()
    st = _state(tmp_path, _ref(tmp_path / "ref", screenshot=False))
    st.browser_screenshot = SimpleNamespace(image_block=lambda: {"type": "image"})
    monkeypatch.setattr(style, "_screenshots_ok", lambda state: True)
    called = AsyncMock()
    monkeypatch.setattr(style, "_repair", called)
    await style.check_and_repair(st)
    st.session._llm.generate_object.assert_not_called()
    called.assert_not_called()
    assert st.style_checked and any(t.node == "style_check" and t.outcome == "skipped" for t in st.trace)


async def test_a_page_that_differs_gets_one_repair(tmp_path, monkeypatch):
    (tmp_path / "ref").mkdir()
    st = _state(tmp_path, _ref(tmp_path / "ref", screenshot=True))
    st.browser_screenshot = SimpleNamespace(image_block=lambda: {"type": "image", "source": {}})
    monkeypatch.setattr(style, "_screenshots_ok", lambda state: True)
    st.session._llm.generate_object = AsyncMock(
        return_value=style.StyleComparison(matches=False, differences=["the headline font is too heavy"]),
    )
    repair = AsyncMock(return_value=SimpleNamespace(status="applied", files=["index.html"], reply="lighter"))
    monkeypatch.setattr(style, "_repair", repair)
    await style.check_and_repair(st)
    await style.check_and_repair(st)  # once per run
    repair.assert_awaited_once()
    assert repair.await_args.args[1] == ["the headline font is too heavy"]
    assert not st.verify_warnings


async def test_a_failed_repair_leaves_the_page_and_a_warning(tmp_path, monkeypatch):
    (tmp_path / "ref").mkdir()
    st = _state(tmp_path, _ref(tmp_path / "ref", screenshot=True))
    st.browser_screenshot = SimpleNamespace(image_block=lambda: {"type": "image", "source": {}})
    monkeypatch.setattr(style, "_screenshots_ok", lambda state: True)
    st.session._llm.generate_object = AsyncMock(
        return_value=style.StyleComparison(matches=False, differences=["no logo"]),
    )
    monkeypatch.setattr(style, "_repair", AsyncMock(return_value=SimpleNamespace(status="restored", error="check failed")))
    await style.check_and_repair(st)
    assert st.verify_warnings == ["the page's look still differs from the site: no logo"]


async def test_a_matching_page_is_left_alone(tmp_path, monkeypatch):
    (tmp_path / "ref").mkdir()
    st = _state(tmp_path, _ref(tmp_path / "ref", screenshot=True))
    st.browser_screenshot = SimpleNamespace(image_block=lambda: {"type": "image", "source": {}})
    monkeypatch.setattr(style, "_screenshots_ok", lambda state: True)
    st.session._llm.generate_object = AsyncMock(return_value=style.StyleComparison(matches=True))
    repair = AsyncMock()
    monkeypatch.setattr(style, "_repair", repair)
    await style.check_and_repair(st)
    repair.assert_not_called()


# ── the tools ───────────────────────────────────────────────────────────


async def test_the_capture_tool_registers_a_reference(site, monkeypatch):
    from anton.core.tools.capture_site_style import handle_capture_site_style

    session = SimpleNamespace(_settings=SimpleNamespace(artifact_editor="on"))
    outcome = await handle_capture_site_style(session, {"url": site.url})
    assert outcome.ok is True and "style reference `style-127-0-0-1`" in outcome.content
    ref = sr.lookup(session, "style-127-0-0-1")
    assert ref is not None and ref.method == "http"


async def test_the_capture_tool_does_not_register_a_js_shell(site):
    from anton.core.tools.capture_site_style import handle_capture_site_style

    site.routes["/"] = ("text/html", b'<html><body><div id="root"></div><script src="/app.js"></script></body></html>')
    session = SimpleNamespace()
    outcome = await handle_capture_site_style(session, {"url": site.url})
    assert outcome.ok is False and outcome.reason == "site_is_js_shell"
    assert sr.references_of(session) == {}


async def test_the_capture_tool_uses_the_browser_only_when_it_shows_the_site(site, monkeypatch):
    from anton.core.tools import capture_site_style as tool

    client = SimpleNamespace(screenshot=AsyncMock(return_value=(PNG, (10, 10))))
    on_site = SimpleNamespace(opened=True, page=SimpleNamespace(url=site.url + "about"), client=client, session_id="p")
    session = SimpleNamespace(_browser_config=object(), _browser_state=on_site)
    outcome = await tool.handle_capture_site_style(session, {"url": site.url})
    assert "(method: browser)" in outcome.content
    client.screenshot.assert_awaited_once()
    # Browser mode off, or the browser elsewhere: plain HTTP, no screenshot, nothing navigated.
    elsewhere = SimpleNamespace(opened=True, page=SimpleNamespace(url="https://other.test/"), client=client, session_id="p")
    for session in (SimpleNamespace(_browser_state=on_site), SimpleNamespace(_browser_config=object(), _browser_state=elsewhere)):
        outcome = await tool.handle_capture_site_style(session, {"url": site.url})
        assert "(method: http)" in outcome.content and "screenshot: none" in outcome.content
    assert client.screenshot.await_count == 1


async def test_generate_artifact_refuses_an_unknown_reference(monkeypatch, tmp_path):
    from anton.core.tools import tool_handlers as th

    class _Artifact:
        type = "html-app"
        slug = "a"
        primary = "index.html"

    class _Store:
        def open(self, slug):
            return _Artifact()

        def folder_for(self, slug):
            return tmp_path

        def is_read_only(self, slug):
            return False

    monkeypatch.setattr(th, "resolve_artifact_store", lambda session: _Store())
    items = [item async for item in th.handle_generate_artifact(SimpleNamespace(), {
        "slug": "a", "user_request": "r", "agent_understanding": "u", "user_language": "English",
        "style_reference": "style-nope",
    })]
    assert "no style reference `style-nope`" in str(items[-1])


async def test_generate_artifact_forwards_a_known_reference(monkeypatch, tmp_path):
    from anton.core.tools import tool_handlers as th

    captured = {}

    async def fake_generate(**kw):
        captured.update(kw)
        return {"files_written": [], "summary": "s", "trace": []}

    monkeypatch.setattr("anton.core.tools.generate_artifact.generate", fake_generate, raising=False)

    class _Artifact:
        type = "html-app"
        slug = "a"
        primary = "index.html"

    class _Store:
        def open(self, slug):
            return _Artifact()

        def folder_for(self, slug):
            return tmp_path

        def is_read_only(self, slug):
            return False

    monkeypatch.setattr(th, "resolve_artifact_store", lambda session: _Store())
    session = SimpleNamespace()
    (tmp_path / "ref").mkdir()
    ref = _ref(tmp_path / "ref", screenshot=False)
    sr.register(session, ref)
    async for _ in th.handle_generate_artifact(session, {
        "slug": "a", "user_request": "r", "agent_understanding": "u", "user_language": "English",
        "style_reference": "style-acme",
    }):
        pass
    assert captured["style_reference"] is ref


def test_a_hostile_font_name_cannot_close_the_rule(tmp_path):
    (tmp_path / "ref").mkdir()
    ref = _ref(tmp_path / "ref", screenshot=False)
    ref.font_faces[0].family = 'Acme"}</style><script>alert(1)</script>'
    ref.font_faces[0].weight = "700;}x{"
    css = sr.font_face_css(ref, {"font-acme-700.woff2": 'assets/f.woff2")x'})
    assert "<" not in css and ">" not in css and "(1)" not in css
    family = css.split("font-family:")[1].split(";")[0]
    assert family.count('"') == 2 and "}" not in family
    assert 'url("assets/f.woff2x")' in css and "font-weight: 700x;" in css


def test_single_file_staging_respects_what_attachments_left(tmp_path):
    (tmp_path / "ref").mkdir()
    ref = _ref(tmp_path / "ref", screenshot=False)
    art = tmp_path / "art"
    art.mkdir()
    result = attachments.stage_style_assets(ref, art, into_assets=False, embed_budget=10)
    assert result.paths == {} and len(result.skipped) == 2


async def test_the_canvas_code_is_found_through_a_module_import(site, tmp_path):
    site.routes["/app.js"] = ("text/javascript", b'import{t as e}from"./field.js";e(document.querySelector("canvas"))')
    site.routes["/field.js"] = ("text/javascript", b"export function t(m){var g=m.getContext('2d');g.fillText('>',1,1)}")
    ref = await sr.capture(site.url, tmp_path, ref_id="x")
    assert "getContext('2d')" in ref.pattern_code
    assert not list(tmp_path.glob("*.js"))


async def test_a_variable_font_keeps_its_weight_range(site, tmp_path):
    site.routes["/main.css"] = ("text/css", MAIN_CSS.replace("font-weight: 700; unicode-range: U+0000-00FF",
                                                             "font-weight: 100 900; unicode-range: U+0000-00FF").encode())
    ref = await sr.capture(site.url, tmp_path, ref_id="x")
    assert [f.weight for f in ref.font_faces] == ["100 900"]
    css = sr.font_face_css(ref, {ref.font_faces[0].asset: "assets/f.woff2"})
    assert "font-weight: 100 900;" in css


def test_the_heros_rules_win_the_budget(monkeypatch):
    monkeypatch.setattr(sr, "MAX_CSS_DIGEST_CHARS", 120)
    css = ".nav-a { color: red; padding: 1px 2px 3px 4px }\\n" * 3 + ".hero-title { font-size: 80px }"
    sheet = sr.parse_css(css.replace("\\\\n", "\\n"), base="https://x.test/")
    digest, *_ = sr.css_digest(
        [sheet], {"nav-a", "hero-title"}, set(), set(), first=({"hero-title"}, set(), set()),
    )
    assert ".hero-title" in digest and "more rules cut" in digest


async def test_an_address_with_credentials_is_refused(tmp_path):
    with pytest.raises(sr.CaptureError, match="without a username or password"):
        await sr.capture("https://user:secret@acme.test/", tmp_path, ref_id="x")


# ── edit_artifact with a style reference ────────────────────────────────


async def test_an_edit_gets_the_files_and_the_sites_css(tmp_path, monkeypatch):
    from anton.core.tools.edit_artifact import handle_edit_artifact
    from tests.test_artifact_editor_loop import COLOR_PATCH, ScriptedLLM, diff, reply
    from tests.test_edit_artifact_tool import _artifact, _drive, _session as edit_session

    store, slug = _artifact(tmp_path)
    llm = ScriptedLLM([reply(diff(COLOR_PATCH, note="Navy, like the site."))])
    session = edit_session(tmp_path, llm)
    session._settings = SimpleNamespace(multi_file_artifacts=True)
    (tmp_path / "ref").mkdir()
    ref = _ref(tmp_path / "ref", screenshot=False)
    sr.register(session, ref)
    _, outcome = await _drive(session, {"slug": slug, "task": "a slide like acme.test", "style_reference": ref.id})
    assert outcome.ok is True
    folder = store.folder_for(slug)
    assert (folder / "assets/logo.svg").is_file() and (folder / "assets/font-acme-700.woff2").is_file()
    sent = json.dumps(llm.calls, default=str)
    assert "## Style reference" in sent and "assets/logo.svg" in sent and "--brand: #4a9fb0;" in sent


async def test_a_rolled_back_edit_takes_its_style_files_with_it(tmp_path):
    from tests.test_artifact_editor_loop import COLOR_PATCH, ScriptedLLM, diff, reply
    from tests.test_edit_artifact_tool import _artifact, _drive, _session as edit_session

    store, slug = _artifact(tmp_path)
    llm = ScriptedLLM([reply(diff(COLOR_PATCH, complete=False)), RuntimeError("boom")])
    session = edit_session(tmp_path, llm)
    session._settings = SimpleNamespace(multi_file_artifacts=True)
    (tmp_path / "ref").mkdir()
    ref = _ref(tmp_path / "ref", screenshot=False)
    sr.register(session, ref)
    _, outcome = await _drive(session, {"slug": slug, "task": "restyle", "style_reference": ref.id})
    assert outcome.ok is False
    assert not (store.folder_for(slug) / "assets/logo.svg").exists()


async def test_an_edit_with_an_unknown_reference_is_refused(tmp_path):
    from tests.test_artifact_editor_loop import ScriptedLLM
    from tests.test_edit_artifact_tool import _artifact, _drive, _session as edit_session

    _, slug = _artifact(tmp_path)
    _, outcome = await _drive(edit_session(tmp_path, ScriptedLLM([])),
                              {"slug": slug, "task": "restyle", "style_reference": "style-gone"})
    assert outcome.ok is False and outcome.reason == "unknown_style_reference"


def test_hostile_css_stays_linear():
    import time

    started = time.monotonic()
    sr.parse_css("/*" * 200_000 + ".a{b:c}", base="https://x.test/")
    assert len(sr.css_urls('url("' * 200_000)) <= sr.MAX_URLS_PER_VALUE
    assert sr.css_urls('url("never closed') == []
    assert len(sr.css_urls("url(a) " * 100)) == sr.MAX_URLS_PER_VALUE
    sheet = sr.parse_css(".hero{background:" + 'url("' * 50_000 + "}", base="https://x.test/")
    sr.css_digest([sheet], {"hero"}, set(), set())
    assert time.monotonic() - started < 5


def test_css_urls_reads_every_form():
    assert sr.css_urls("""url(a.png), url( "b c.svg" ), url('d.woff2') format("woff2"), URL(e)""") == [
        "a.png", "b c.svg", "d.woff2", "e",
    ]


def test_release_deletes_every_folder(tmp_path):
    session = SimpleNamespace()
    folder = tmp_path / "r"
    folder.mkdir()
    sr.register(session, sr.StyleReference(id="a", url="u", folder=str(folder), method="http"))
    sr.release_references(session)
    assert not folder.exists() and sr.references_of(session) == {}
    sr.release_references(SimpleNamespace())  # nothing held: nothing to do
