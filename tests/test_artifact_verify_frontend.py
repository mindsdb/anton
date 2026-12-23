from __future__ import annotations

import re
import time
from pathlib import Path
from urllib.parse import urlparse

import pytest

from anton.core.artifacts import html_lint
from anton.core.artifacts.html_lint import HtmlFinding
from anton.core.artifacts.page_checker import LocalBrowserChecker
from anton.core.artifacts.render_check import ViewCoverage
from anton.core.tools.generate_artifact import verifiers
from anton.core.tools.generate_artifact.verifiers import (
    verify_frontend,
    verify_app_live,
    verify_frontend_live,
)


def quoted_hosts(warning: str) -> set[str]:
    """The host of each address a verifier warning quotes."""
    return {urlparse(url).hostname for url in re.findall(r"'(https?://[^']+)'", warning)}


GOOD = """<!doctype html><html><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<meta name="api-base" content="">
<script src="https://cdn.jsdelivr.net/npm/echarts@5/dist/echarts.min.js"></script>
</head><body>
<div id="kpi-revenue"></div>
<script>
const API_BASE = document.querySelector('meta[name="api-base"]')?.content || "";
const api = (p) => `${API_BASE}${p}`;
fetch(api('/api/items'));
</script>
</body></html>"""


def test_good_fullstack_frontend_passes():
    r = verify_frontend(GOOD, is_fullstack=True)
    assert r.ok, r.errors


def test_markup_shown_as_text_is_error():
    html = GOOD.replace('<div id="kpi-revenue"></div>', '<div id="kpi-revenue">&lt;svg viewBox="0 0 9 9"&gt;</div>')
    r = verify_frontend(html, is_fullstack=True)
    assert not r.ok
    assert any("HTML tags as text" in e and "<svg viewBox" in e for e in r.errors)


def test_missing_viewport_is_error():
    html = GOOD.replace('<meta name="viewport" content="width=device-width, initial-scale=1.0">', "")
    r = verify_frontend(html, is_fullstack=True)
    assert not r.ok
    assert any("viewport" in e for e in r.errors)


def test_missing_api_base_is_error_for_fullstack():
    html = GOOD.replace('<meta name="api-base" content="">', "")
    r = verify_frontend(html, is_fullstack=True)
    assert not r.ok
    assert any("api-base" in e for e in r.errors)


def test_absolute_fetch_url_is_error():
    html = GOOD.replace("fetch(api('/api/items'))", "fetch('http://localhost:8000/api/items')")
    r = verify_frontend(html, is_fullstack=True)
    assert not r.ok
    assert any("absolute" in e.lower() for e in r.errors)


def test_absolute_href_and_img_src_never_fail_the_step():
    """I-17: a dashboard built from a web article links back to it and shows its images.

    Never an error — the accepted PRD asks for exactly these, and the previous
    rule failed two correct artifacts in a row. A link is not flagged at all;
    an external image or stylesheet gets the advisory warning, since the app
    preview's content security policy does not load it. Verified for both
    artifact shapes because `_VERIFIER_CONTRACT` is shared. (A font is not
    such a stylesheet: an unverified one is an error, `test_web_fonts`.)
    """
    html = GOOD.replace(
        '<div id="kpi-revenue"></div>',
        '<a href="https://example.com/articles/1074010/">Source</a>'
        '<img src="https://images.example.com/upload_files/a.png">'
        '<link href="https://example.com/theme.css" rel="stylesheet">',
    )
    for is_fullstack in (True, False):
        r = verify_frontend(html, is_fullstack=is_fullstack)
        assert r.ok, r.errors
        external = [w for w in r.warnings if w.startswith("External resource the app preview does not load")]
        assert len(external) == 1
        assert "images.example.com/upload_files/a.png" in external[0]
        assert {"images.example.com", "example.com"} <= quoted_hosts(external[0])
        assert "example.com/articles" not in external[0]


def test_absolute_fetch_url_is_still_an_error_next_to_absolute_href():
    """Dropping the href/src rule must not weaken the fetch() one."""
    html = GOOD.replace(
        "fetch(api('/api/items'))", "fetch('http://localhost:8000/api/items')"
    ).replace('<div id="kpi-revenue"></div>', '<a href="https://example.com/src">src</a>')
    r = verify_frontend(html, is_fullstack=True)
    assert not r.ok
    assert any("fetch()" in e for e in r.errors)


def test_bare_path_backend_call_is_error_for_fullstack():
    html = GOOD.replace("fetch(api('/api/items'))", "fetch('/items')")
    r = verify_frontend(html, is_fullstack=True)
    assert not r.ok
    assert any("/api/" in e for e in r.errors)


def test_missing_body_is_error():
    r = verify_frontend("<div>no body</div>", is_fullstack=False)
    assert not r.ok
    assert any("body" in e.lower() for e in r.errors)


def test_forbidden_globals_are_errors():
    html = GOOD.replace("</script>", "window.__antonCommentsLayer = 1;</script>")
    r = verify_frontend(html, is_fullstack=True)
    assert not r.ok
    assert any("__antonCommentsLayer" in e for e in r.errors)


def test_missing_ids_is_only_a_warning():
    html = GOOD.replace('<div id="kpi-revenue"></div>', "<div></div>")
    r = verify_frontend(html, is_fullstack=True)
    assert r.ok  # warning, not error
    assert r.warnings


def test_html_app_does_not_require_api_base():
    html = GOOD.replace('<meta name="api-base" content="">', "").replace("fetch(api('/api/items'));", "")
    r = verify_frontend(html, is_fullstack=False)
    assert r.ok, r.errors


def test_universal_important_at_top_level_is_error():
    html = GOOD.replace(
        "</head>", "<style>* { margin: 0 !important; }</style></head>"
    )
    r = verify_frontend(html, is_fullstack=True)
    assert not r.ok
    assert any("!important" in e for e in r.errors)


def test_universal_important_in_reduced_motion_media_is_allowed():
    """The standard accessibility reset must not fail the artifact."""
    html = GOOD.replace(
        "</head>",
        "<style>@media (prefers-reduced-motion: reduce) {\n"
        "  * { animation: none !important; transition: none !important; }\n"
        "}</style></head>",
    )
    r = verify_frontend(html, is_fullstack=True)
    assert r.ok, r.errors


def test_universal_important_in_print_media_is_allowed():
    html = GOOD.replace(
        "</head>",
        "<style>@media print { * { background: none !important; } }</style></head>",
    )
    r = verify_frontend(html, is_fullstack=True)
    assert r.ok, r.errors


def test_universal_important_in_other_media_is_still_error():
    html = GOOD.replace(
        "</head>",
        "<style>@media (max-width: 600px) { * { display: block !important; } }</style></head>",
    )
    r = verify_frontend(html, is_fullstack=True)
    assert not r.ok
    assert any("!important" in e for e in r.errors)


def test_universal_important_after_exempt_media_block_is_still_error():
    """The exemption must end where the @media block's braces end — a nested
    rule block inside the media query must not extend the span."""
    html = GOOD.replace(
        "</head>",
        "<style>@media print { .slide { display: flex !important; } }\n"
        "* { color: red !important; }</style></head>",
    )
    r = verify_frontend(html, is_fullstack=True)
    assert not r.ok
    assert any("!important" in e for e in r.errors)


def test_unclosed_script_block_is_error():
    html = GOOD.replace("</script>\n</body>", "\n</body>")
    assert "</script" in html  # the CDN script tag is still closed
    html = html.replace("</script>", "", 1).replace("</script>", "", 1)
    # now no closing tag remains anywhere
    assert "</script" not in html and "<script" in html
    r = verify_frontend(html, is_fullstack=True)
    assert not r.ok
    assert any("never closes" in e for e in r.errors)


# ── verify_frontend_live: the headless-browser gate (html_lint) ──────────────

@pytest.fixture(autouse=True)
def _no_render_check_service(monkeypatch):
    """These tests cover the local browser; the service has its own tests."""
    monkeypatch.delenv("ANTON_RENDER_CHECK_URL", raising=False)


def test_live_check_is_unverified_when_no_browser_can_run(monkeypatch):
    """`None` from lint_html (no ANTON_HTML_LINT_BROWSER, timeout, garbage
    output) is "could not check", not "clean" — the caller must be able to
    tell the two apart, so it comes back `unverified` with the reason."""
    monkeypatch.setattr(html_lint, "lint_html", lambda path, *, cell_sandbox, hosts=(): None)
    monkeypatch.delenv("ANTON_HTML_LINT_BROWSER", raising=False)
    check = verify_frontend_live(Path("/tmp/x/index.html"), cell_sandbox=None)
    assert check.status == "unverified"
    assert check.reason == "no headless browser configured (ANTON_HTML_LINT_BROWSER unset)"
    assert check.verdict.errors == [] and check.screenshot is None


def test_live_check_clean_page_is_an_empty_verdict(monkeypatch):
    monkeypatch.setattr(html_lint, "lint_html", lambda path, *, cell_sandbox, hosts=(): [])
    check = verify_frontend_live(Path("/tmp/x/index.html"), cell_sandbox=None)
    assert check.status == "passed" and check.verdict.ok and check.verdict.warnings == []


def test_the_local_browser_vouches_for_the_page_as_it_opens_only(monkeypatch):
    """It presses no tab or toggle, so its pass covers the page as it opens
    and names nothing it left unopened. A page it could not load names no
    view at all."""
    monkeypatch.setattr(html_lint, "lint_html", lambda path, *, cell_sandbox, hosts=(): [])
    check = verify_frontend_live(Path("/tmp/x/index.html"), cell_sandbox=None)
    assert check.coverage == ViewCoverage(checked="as it opens", unchecked=[])

    monkeypatch.setattr(html_lint, "lint_html", lambda path, *, cell_sandbox, hosts=(): None)
    assert verify_frontend_live(Path("/tmp/x/index.html"), cell_sandbox=None).coverage is None


def test_live_check_maps_findings_to_errors_and_a_warning(monkeypatch):
    """Console errors, missing local files and crashes fail the step with the
    browser's own detail carried through; an empty render is advisory."""
    monkeypatch.setattr(html_lint, "lint_html", lambda path, *, cell_sandbox, hosts=(): [
        HtmlFinding(kind="console_error", detail="Uncaught ReferenceError: state is not defined (line 4)"),
        HtmlFinding(kind="failed_request", detail="file:///tmp/x/missing.js — net::ERR_FILE_NOT_FOUND"),
        HtmlFinding(kind="crashed", detail="renderer process crashed while loading the page"),
        HtmlFinding(kind="empty_page", detail="page rendered with no visible text or elements"),
    ])
    check = verify_frontend_live(Path("/tmp/x/index.html"), cell_sandbox=None)
    assert check.status == "failed"
    verdict = check.verdict
    assert not verdict.ok
    assert verdict.errors == [
        "Loaded in a headless browser, the page logged a console error: "
        "Uncaught ReferenceError: state is not defined (line 4)",
        "Loaded in a headless browser, the page requested a local file that "
        "does not exist: file:///tmp/x/missing.js — net::ERR_FILE_NOT_FOUND",
        "Loaded in a headless browser, the page crashed the renderer process.",
    ]
    assert verdict.warnings == [
        "Loaded in a headless browser, the page rendered no visible text or elements."
    ]


def test_live_check_hands_the_browser_an_absolute_path(monkeypatch):
    """Electron's loadFile resolves a relative path against its own app dir
    and reports the page as not found."""
    seen: list[Path] = []

    def fake_lint(path, *, cell_sandbox, hosts=()):
        seen.append(path)
        return []

    monkeypatch.setattr(html_lint, "lint_html", fake_lint)
    verify_frontend_live(Path("relative/index.html"), cell_sandbox=None)
    assert seen == [Path("relative/index.html").resolve()]
    assert seen[0].is_absolute()


# ── the skip reason: three causes, three fixes ─────────────────────

def test_skip_reason_names_the_unset_variable(monkeypatch):
    monkeypatch.delenv("ANTON_HTML_LINT_BROWSER", raising=False)
    assert LocalBrowserChecker().skip_reason(sandboxed=False) == (
        "no headless browser configured (ANTON_HTML_LINT_BROWSER unset)"
    )


def test_skip_reason_names_a_path_that_is_not_executable(monkeypatch, tmp_path):
    """Seen live: the trace said "unset" for what could
    as well have been a wrong path — this is the case the old message hid."""
    monkeypatch.setenv("ANTON_HTML_LINT_BROWSER", str(tmp_path / "no-such-electron"))
    reason = LocalBrowserChecker().skip_reason(sandboxed=False)
    assert reason.startswith("ANTON_HTML_LINT_BROWSER names no executable")
    assert "no-such-electron" in reason


def test_skip_reason_blames_the_run_when_the_browser_exists(monkeypatch, tmp_path):
    fake = tmp_path / "electron"
    fake.write_text("#!/bin/sh\nexit 0\n")
    fake.chmod(0o755)
    monkeypatch.setenv("ANTON_HTML_LINT_BROWSER", str(fake))
    reason = LocalBrowserChecker().skip_reason(sandboxed=False)
    assert reason.startswith("browser configured but the check produced no result")
    assert "8s" in reason


TAILWIND_CDN = '<script src="https://cdn.jsdelivr.net/npm/@tailwindcss/browser@4"></script>'


def test_tailwind_cdn_is_not_flagged():
    """The design rules recommend Tailwind via CDN, so the CDN warning must not
    contradict them — it would ride the retry message next to real errors."""
    html = GOOD.replace("</head>", TAILWIND_CDN + "</head>")
    r = verify_frontend(html, is_fullstack=True)
    assert r.ok, r.errors
    assert not r.warnings, r.warnings


def test_tailwind_from_its_own_cdn_is_flagged_because_the_preview_blocks_the_host():
    """Matched by host: the preview's `script-src` names only cdn.jsdelivr.net,
    so the Tailwind play CDN never loads there whatever the library is."""
    html = GOOD.replace("</head>", '<script src="https://cdn.tailwindcss.com"></script></head>')
    r = verify_frontend(html, is_fullstack=True)
    assert r.ok, r.errors
    assert len(r.warnings) == 1 and quoted_hosts(r.warnings[0]) == {"cdn.tailwindcss.com"}


def test_other_library_cdn_is_still_a_warning():
    html = GOOD.replace("</head>", '<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script></head>')
    r = verify_frontend(html, is_fullstack=True)
    assert r.ok, r.errors
    assert len(r.warnings) == 1
    assert r.warnings[0].startswith("External resource the app preview does not load: ")
    assert "cdn.plot.ly" in r.warnings[0]


@pytest.mark.parametrize("markup", [
    # A library named like an allowed one, from a host the preview blocks.
    '<script src="https://unpkg.com/echarts@5.5.1/dist/echarts.min.js"></script>',
    '<script src="//unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>',
    '<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/leaflet@1.9.4/dist/leaflet.css">',
    "<link href='https://unpkg.com/leaflet/dist/leaflet.css' rel=stylesheet>",
    '<img src="https://tile.openstreetmap.org/1/0/0.png">',
    '<script type="module">import * as THREE from "https://unpkg.com/three@0.169.0/build/three.module.js";</script>',
], ids=["echarts-on-unpkg", "protocol-relative", "jsdelivr-stylesheet", "bare-rel", "tile-image", "module-import"])
def test_a_resource_the_preview_blocks_is_a_warning_by_host(markup):
    """The old check matched library names and passed an `echarts` script from
    unpkg, and never looked at stylesheets or images."""
    r = verify_frontend(GOOD.replace("</head>", markup + "</head>"), is_fullstack=False)
    assert r.ok, r.errors
    assert [w for w in r.warnings if w.startswith("External resource the app preview does not load: ")], r.warnings


@pytest.mark.parametrize("markup", [
    '<script src="https://cdn.jsdelivr.net/npm/@tailwindcss/browser@4.3.3"></script>',
    '<script src="https://cdn.jsdelivr.net/npm/d3@7.9.0/dist/d3.min.js"></script>',
    '<script type="module">import * as THREE from "https://cdn.jsdelivr.net/npm/three@0.169.0/build/three.module.js";</script>',
    '<img src="data:image/png;base64,iVBORw0KGgo=">',
    '<img src="logo.png">',
    '<link rel="icon" href="https://example.com/favicon.ico">',
    '<a href="https://example.com/source">Source</a>',
], ids=["tailwind", "d3", "module-import", "data-image", "relative-image", "icon-link", "anchor"])
def test_what_the_preview_loads_is_not_flagged(markup):
    r = verify_frontend(GOOD.replace("</head>", markup + "</head>"), is_fullstack=False)
    assert not [w for w in r.warnings if w.startswith("External resource")], r.warnings


# ── the API contract from the page's side (I-34) ────────────────────────────

_PATHS = {"/api/items", "/api/rooms/{}", "/api/rooms/{}/moves"}


def _page(script: str) -> str:
    return GOOD.replace("fetch(api('/api/items'));", script)


def test_calls_inside_the_contract_pass_in_every_literal_shape():
    html = _page(
        "fetch(api('/api/items'));\n"
        'fetch(api("/api/items?limit=5"));\n'
        "fetch(api(`/api/rooms/${code}`));\n"
        "fetch(api(`/api/rooms/${code}/moves`), {method: 'POST'});\n"
        "fetch(`${API_BASE}/api/items`);\n"
        "fetch(api('/api/health'));\n"
        "fetch(api(url));\n"
    )
    r = verify_frontend(html, is_fullstack=True, api_paths=_PATHS)
    assert r.ok, r.errors


def test_a_literal_prefix_joined_with_plus_is_not_compared():
    """`fetch(api('/api/rooms/' + code))` builds the
    contract's `/api/rooms/{code}` by concatenation. The literal alone
    normalised to `/api/rooms`, which the contract does not have, and a
    correct page failed verification. A prefix before `+` is skipped like
    a variable; the same literal on its own is still compared."""
    ok = _page("fetch(api('/api/rooms/' + code));\nfetch(api(\"/api/rooms/\" + code + '/moves'), {method: 'POST'});")
    assert verify_frontend(ok, is_fullstack=True, api_paths=_PATHS).ok

    alone = _page("fetch(api('/api/rooms/'));")
    r = verify_frontend(alone, is_fullstack=True, api_paths=_PATHS)
    assert not r.ok and any(e.startswith("fetch() calls `") for e in r.errors)


def test_a_call_outside_the_contract_is_error_and_names_the_contract():
    html = _page("fetch(api(`/api/rooms/${code}/state`));")
    r = verify_frontend(html, is_fullstack=True, api_paths=_PATHS)
    assert not r.ok
    [err] = [e for e in r.errors if e.startswith("fetch() calls `")]
    assert "`/api/rooms/${code}/state`" in err
    assert "/api/rooms/{}/moves" in err


def test_no_contract_and_html_app_skip_the_comparison():
    html = _page("fetch(api('/api/anything'));")
    assert verify_frontend(html, is_fullstack=True).ok
    assert verify_frontend(html, is_fullstack=True, api_paths=None).ok
    page = html.replace('<meta name="api-base" content="">', "")
    assert verify_frontend(page, is_fullstack=False, api_paths=_PATHS).ok


# ── verify_app_live: the served fullstack page (S-02) ───────────────────────

def test_served_check_is_skipped_when_no_browser_can_run(monkeypatch):
    monkeypatch.setattr(html_lint, "lint_url", lambda url, *, cell_sandbox: None)
    assert verify_app_live("http://127.0.0.1:5000", cell_sandbox=None) is None


def test_served_check_hands_the_url_through_unchanged(monkeypatch):
    seen: list[str] = []

    def fake(url, *, cell_sandbox):
        seen.append(url)
        return []
    monkeypatch.setattr(html_lint, "lint_url", fake)
    verdict = verify_app_live("http://127.0.0.1:5000", cell_sandbox=None)
    assert verdict is not None and verdict.ok
    assert seen == ["http://127.0.0.1:5000"]


def test_served_check_words_a_failed_request_as_a_url_not_a_local_file(monkeypatch):
    """Over http a 404 from the page's own origin is a missing asset in
    static/ or a route the backend does not serve — the message says URL,
    and the console-error / crash / empty-page wording stays shared."""
    monkeypatch.setattr(html_lint, "lint_url", lambda url, *, cell_sandbox: [
        HtmlFinding(kind="failed_request", detail="http://127.0.0.1:5000/api/items — HTTP 404"),
        HtmlFinding(kind="console_error", detail="Uncaught TypeError: rows is undefined (line 12)"),
        HtmlFinding(kind="crashed", detail="renderer process crashed while loading the page"),
        HtmlFinding(kind="empty_page", detail="page rendered with no visible text or elements"),
    ])
    verdict = verify_app_live("http://127.0.0.1:5000", cell_sandbox=None)
    assert verdict is not None and not verdict.ok
    assert verdict.errors == [
        "Loaded in a headless browser from the running backend, the page requested "
        "a URL that failed: http://127.0.0.1:5000/api/items — HTTP 404",
        "Loaded in a headless browser, the page logged a console error: "
        "Uncaught TypeError: rows is undefined (line 12)",
        "Loaded in a headless browser, the page crashed the renderer process.",
    ]
    assert verdict.warnings == [
        "Loaded in a headless browser, the page rendered no visible text or elements."
    ]


# ── Root-relative paths ──────────────────────────────────────────────────────

_ROOT_RELATIVE = "Root-relative path is not allowed: "
_PAGE_KINDS = pytest.mark.parametrize("is_fullstack", [True, False])


def _with_markup(markup: str, html: str = GOOD) -> str:
    return html.replace('<div id="kpi-revenue"></div>', f'<div id="kpi-revenue"></div>{markup}')


def _root_relative_error(html: str, *, is_fullstack: bool) -> str:
    r = verify_frontend(html, is_fullstack=is_fullstack)
    [err] = [e for e in r.errors if e.startswith(_ROOT_RELATIVE)]
    return err


@_PAGE_KINDS
@pytest.mark.parametrize(
    "markup, shown",
    [
        ('<img src="/logo.png">', "src='/logo.png'"),
        ('<IMG SRC="/logo.png">', "src='/logo.png'"),
        ("<a href='/about'>About</a>", "href='/about'"),
        ('<a href="/">Home</a>', "href='/'"),
        ('<base href="/">', "href='/'"),
        ('<link rel="stylesheet" href="/styles.css">', "href='/styles.css'"),
        ('<link rel="preload" href="/font.woff2" as="font">', "href='/font.woff2'"),
        ('<script src="/app.js"></script>', "src='/app.js'"),
        ("<img src=/logo.png>", "src='/logo.png'"),
        ('<a\n  class="nav"\n  href="/docs">Docs</a>', "href='/docs'"),
        ('<svg><use xlink:href="/sprite.svg#icon"></use></svg>', "href='/sprite.svg#icon'"),
        ('<a href=" /x">X</a>', "href='/x'"),
        ('<img alt="a < b" src="/x.png">', "src='/x.png'"),
        # HTML held in a JS string, which innerHTML turns into a real link.
        ('<script>const s = "<a href=\\"/wiki/Foo\\">Foo</a>";</script>', "href='/wiki/Foo'"),
    ],
)
def test_root_relative_src_or_href_is_error(markup, shown, is_fullstack):
    """A path from the root drops the path prefix the page is served under."""
    assert shown in _root_relative_error(_with_markup(markup), is_fullstack=is_fullstack)


@_PAGE_KINDS
def test_every_root_relative_attribute_of_one_tag_is_listed(is_fullstack):
    markup = '<svg><image href="/a.png" xlink:href="/b.png"/></svg>'
    err = _root_relative_error(_with_markup(markup), is_fullstack=is_fullstack)
    assert "href='/a.png', href='/b.png'" in err


@_PAGE_KINDS
@pytest.mark.parametrize(
    "script, shown",
    [
        ("fetch('/api/items');", "fetch('/api/items')"),
        ("fetch(`/api/rooms/${code}`);", "fetch('/api/rooms/${code}')"),
        ('fetch(\n  "/data.json"\n);', "fetch('/data.json')"),
        ("window.fetch('/x');", "fetch('/x')"),
        ("self.fetch('/x');", "fetch('/x')"),
        ("const es = new EventSource('/api/stream');", "EventSource('/api/stream')"),
    ],
)
def test_root_relative_call_is_error(script, shown, is_fullstack):
    """A literal from the root instead of `api()` misses the same prefix."""
    assert shown in _root_relative_error(_page(script), is_fullstack=is_fullstack)


@_PAGE_KINDS
@pytest.mark.parametrize(
    "markup",
    [
        '<img src="https://images.example.com/a.png">',
        '<a href="http://example.com/">Source</a>',
        '<script src="//cdn.example.com/lib.js"></script>',
        '<img src="data:image/png;base64,iVBORw0KGgo=">',
        '<img src="blob:https://example.com/0f4c">',
        '<a href="#top">Top</a>',
        '<a href="mailto:team@example.com">Mail</a>',
        '<img src="logo.png">',
        '<img src="./logo.png">',
        '<a href="../other/index.html">Other</a>',
        '<script src="static/app.js"></script>',
        '<img data-src="/lazy.png" src="lazy.png">',
        '<a data-href="/x" href="x">X</a>',
        '<img src="/\\evil.example/a.png">',
        # <link>s that load nothing into a framed page.
        '<link rel="icon" href="/favicon.ico">',
        '<link rel="shortcut icon" href="/favicon.ico">',
        '<link rel="apple-touch-icon" href="/apple-touch-icon.png">',
        '<link rel="manifest" href="/site.webmanifest">',
        '<link rel="canonical" href="/">',
        "<link rel=icon href=/favicon.ico>",
    ],
)
def test_allowed_src_and_href_values_pass(markup, is_fullstack):
    r = verify_frontend(_with_markup(markup), is_fullstack=is_fullstack)
    assert r.ok, r.errors


@_PAGE_KINDS
@pytest.mark.parametrize(
    "script",
    [
        "fetch(api('/api/items'));",
        "fetch(`${API_BASE}/api/items`);",
        "fetch('data.json');",
        "fetch('//cdn.example.com/x.json');",
        "fetch('/\\evil.example/x');",
        "router.prefetch('/page');",
        "cache.fetch('/users');",
        "new EventSource(api('/api/stream'));",
    ],
)
def test_allowed_calls_pass(script, is_fullstack):
    """Other rules may still object (rule 5 to `//cdn` on a fullstack page);
    this one does not."""
    r = verify_frontend(_page(script), is_fullstack=is_fullstack)
    assert not [e for e in r.errors if e.startswith(_ROOT_RELATIVE)], r.errors


def test_api_address_set_from_js_passes():
    html = _with_markup(
        '<a id="export">Export</a>',
        _page("document.getElementById('export').href = api('/api/export');"),
    )
    r = verify_frontend(html, is_fullstack=True)
    assert r.ok, r.errors


def test_message_lists_each_value_once_in_page_order():
    html = _with_markup(
        '<img src="/b.png"><img src="/a.png"><img src="/b.png">', _page("fetch('/api/x');")
    ).replace("</body>", '<img src="/late.png"></body>')
    err = _root_relative_error(html, is_fullstack=True)
    assert err.startswith(
        _ROOT_RELATIVE + "src='/b.png', src='/a.png', fetch('/api/x'), src='/late.png'. "
    )


def test_message_shows_twenty_values_and_counts_the_rest():
    html = _with_markup("".join(f'<img src="/{i}.png">' for i in range(22)))
    err = _root_relative_error(html, is_fullstack=False)
    assert "src='/19.png' and 2 more. " in err
    assert "'/20.png'" not in err and "'/21.png'" not in err


def test_message_keeps_values_that_differ_only_after_the_cut():
    long = "/" + "a" * 100
    html = _with_markup(f'<img src="{long}1"><img src="{long}2">')
    err = _root_relative_error(html, is_fullstack=False)
    assert err.count("src='/") == 2


def test_message_cuts_a_long_value():
    long = "/" + "a" * 120
    err = _root_relative_error(_page(f"fetch(`{long}`);"), is_fullstack=True)
    assert "fetch('" + long[:79] + "…')" in err


def test_fullstack_hints_point_at_api():
    html = _with_markup('<a href="/api/export">Export</a>', _page("fetch('/api/items');"))
    err = _root_relative_error(html, is_fullstack=True)
    for hint in (verifiers._HINT_RELATIVE, verifiers._HINT_API_ATTR, verifiers._HINT_API_CALL):
        assert hint in err
    assert verifiers._HINT_EMBED not in err
    assert verifiers._HINT_STATIC not in err


def test_fullstack_static_hint_only_for_a_file_in_static():
    """`static/app.js` from a page served out of static/ is a 404."""
    in_static = _with_markup('<script src="/static/app.js"></script>')
    assert verifiers._HINT_STATIC in _root_relative_error(in_static, is_fullstack=True)
    assert verifiers._HINT_STATIC not in _root_relative_error(in_static, is_fullstack=False)


def test_api_attribute_hint_only_for_an_api_address():
    err = _root_relative_error(_with_markup('<img src="/logo.png">'), is_fullstack=True)
    assert verifiers._HINT_RELATIVE in err
    assert "api(" not in err


def test_html_app_hints_embed_the_data_and_never_mention_api():
    """The published html-app bundle carries no file a `fetch()` names."""
    call_only = _root_relative_error(_page("fetch('/data.json');"), is_fullstack=False)
    assert verifiers._HINT_EMBED in call_only
    assert verifiers._HINT_RELATIVE not in call_only
    both = _root_relative_error(
        _with_markup('<img src="/logo.png">', _page("fetch('/data.json');")), is_fullstack=False
    )
    assert verifiers._HINT_RELATIVE in both and verifiers._HINT_EMBED in both
    assert "api(" not in call_only + both


@_PAGE_KINDS
def test_message_says_moving_the_path_into_js_does_not_fix_it(is_fullstack):
    """I-17: a retry once passed a text check by moving URLs into JS strings."""
    err = _root_relative_error(_with_markup('<img src="/logo.png">'), is_fullstack=is_fullstack)
    assert err.endswith("Moving the same root-relative path into a JS string does not fix it.")


@_PAGE_KINDS
def test_large_page_with_embedded_data_is_checked_quickly(is_fullstack):
    """A single tag-and-attribute pattern took 12.8 s on 60 KB of `1<b,`,
    minutes on this page. The link opens the page-level gate, so the tag
    scan runs; the limit leaves room for a slow CI runner."""
    data = "1<b," * 65_536  # 256 KB, no `>`
    html = _with_markup(f'<a href="/y">Y</a><script>var d=[{data}];</script>')
    started = time.perf_counter()
    verify_frontend(html, is_fullstack=is_fullstack)
    assert time.perf_counter() - started < 10


def test_long_whitespace_after_an_attribute_name_is_checked_quickly():
    """Two `\\s*` around an optional quote backtracked quadratically: 4.5 s
    on 40 000 spaces with no path after them. The first link opens the
    page-level gate, so the per-tag scan runs over the long one."""
    html = _with_markup('<a href="/y">Y</a><a src=' + " " * 40_000 + "x>")
    started = time.perf_counter()
    verify_frontend(html, is_fullstack=False)
    assert time.perf_counter() - started < 2


def test_tailwind_v4_browserless_cdn_is_rejected():
    for src in (
        "https://cdn.jsdelivr.net/npm/tailwindcss@4.3.3",
        "https://cdn.jsdelivr.net/npm/tailwindcss",
        "https://cdn.jsdelivr.net/npm/tailwindcss@latest",
        "//cdn.jsdelivr.net/npm/tailwindcss@4.1.0",
    ):
        res = verify_frontend(_with_markup(f'<script src="{src}"></script>'), is_fullstack=False)
        assert any("Tailwind v4 script" in e and "@tailwindcss/browser" in e for e in res.errors), src

    # Commented-out script must not trigger (and unclosed comments must stay linear-time)
    commented = _with_markup('<!-- <script src="https://cdn.jsdelivr.net/npm/tailwindcss@4.3.3"></script> -->')
    assert not any("Tailwind v4 script" in e for e in verify_frontend(commented, is_fullstack=False).errors)

    v3 = _with_markup('<script src="https://cdn.jsdelivr.net/npm/tailwindcss@3.4.17"></script>')
    assert not any("Tailwind v4 script" in e for e in verify_frontend(v3, is_fullstack=False).errors)

    good = _with_markup('<script src="https://cdn.jsdelivr.net/npm/@tailwindcss/browser@4"></script>')
    assert not any("Tailwind v4 script" in e for e in verify_frontend(good, is_fullstack=False).errors)


# ── rule 4's exception: data files from jsDelivr ────────────────────────────

_JSDELIVR_FILE = "https://cdn.jsdelivr.net/npm/us-atlas@3.0.1/states-10m.json"


def _absolute_fetch_errors(html: str, **kwargs) -> list[str]:
    r = verify_frontend(html, is_fullstack=kwargs.pop("is_fullstack", False), **kwargs)
    return [e for e in r.errors if e.startswith("Absolute URL is not allowed in fetch() or new EventSource()")]


@pytest.mark.parametrize("call", [
    f"fetch('{_JSDELIVR_FILE}')",
    f'fetch("{_JSDELIVR_FILE}")',
    "fetch('HTTPS://CDN.JSDELIVR.NET/npm/us-atlas@3.0.1/states-10m.json')",
    "fetch('https://cdn.jsdelivr.net/npm/@scope/pkg@1.2.3/data.json')",
    "fetch('https://cdn.jsdelivr.net/npm/us-atlas@3.0.1/states-10m.json?x=1#y')",
])
def test_a_jsdelivr_data_file_may_be_fetched(call):
    html = GOOD.replace("fetch(api('/api/items'))", call)
    assert _absolute_fetch_errors(html) == []


@pytest.mark.parametrize("call", [
    "fetch('http://cdn.jsdelivr.net/npm/us-atlas@3.0.1/states-10m.json')",
    "fetch('https://cdn.jsdelivr.net/gh/someone/repo@1.0.0/data.json')",
    "fetch('https://cdn.jsdelivr.net.evil.com/npm/us-atlas@3.0.1/states-10m.json')",
    "fetch(api('https://cdn.jsdelivr.net/npm/us-atlas@3.0.1/states-10m.json'))",
    "fetch('https://example.com/data.json')",
    "fetch('https://cdn.jsdelivr.net/npm/world-atlas/countries-110m.json')",
    "fetch('https://cdn.jsdelivr.net/npm/world-atlas@latest/countries-110m.json')",
    "fetch('https://cdn.jsdelivr.net/npm/world-atlas@2/countries-110m.json')",
    "fetch('https://cdn.jsdelivr.net/npm/world-atlas@^2.0.2/countries-110m.json')",
    "fetch('https://cdn.jsdelivr.net/npm/../gh/someone/repo@main/data.json')",
    "fetch('https://cdn.jsdelivr.net/npm/us-atlas@3.0.1/../x.json')",
    "fetch('https://cdn.jsdelivr.net/npm/%2e%2e/gh/someone/repo@main/data.json')",
    "fetch('https://cdn.jsdelivr.net/npm/us-atlas@3.0.1/%2E%2E/x.json')",
])
def test_any_other_absolute_fetch_is_still_an_error(call):
    html = GOOD.replace("fetch(api('/api/items'))", call)
    [err] = _absolute_fetch_errors(html)
    assert "https://cdn.jsdelivr.net/npm/" in err
    assert "exact version" in err
    assert "api()" not in err


@pytest.mark.parametrize("call", [
    "cache.fetch('https://example.com/x')",
    "prefetch('https://example.com/x')",
    "myfetch('https://example.com/x')",
])
def test_rule_4_ignores_other_functions_named_like_fetch(call):
    html = GOOD.replace("fetch(api('/api/items'))", call)
    assert _absolute_fetch_errors(html) == []


def test_rule_4_still_sees_window_fetch():
    html = GOOD.replace("fetch(api('/api/items'))", "window.fetch('https://example.com/x')")
    assert len(_absolute_fetch_errors(html)) == 1


def test_fullstack_absolute_fetch_error_points_at_api():
    html = GOOD.replace("fetch(api('/api/items'))", "fetch('https://example.com/data.json')")
    [err] = _absolute_fetch_errors(html, is_fullstack=True)
    assert "https://cdn.jsdelivr.net/npm/" in err
    assert "api()" in err


def test_an_allowed_fetch_does_not_hide_a_disallowed_one():
    html = _page(f"fetch('{_JSDELIVR_FILE}');\nfetch('https://example.com/data.json');")
    [err] = _absolute_fetch_errors(html)
    assert "https://example.com/data.json" in err


def test_a_jsdelivr_fetch_is_not_compared_with_the_api_contract():
    html = _page(f"fetch(api('/api/items'));\nfetch('{_JSDELIVR_FILE}');")
    r = verify_frontend(html, is_fullstack=True, api_paths=_PATHS)
    assert r.ok, r.errors


# ── rule 4 covers new EventSource() and template literals ───────────────────

@pytest.mark.parametrize("call", [
    "new EventSource('https://example.com/stream')",
    'new EventSource("https://example.com/stream")',
    "new window.EventSource('https://example.com/stream')",
    "new EventSource(api('https://example.com/stream'))",
    "fetch(`https://example.com/data.json`)",
    "new EventSource(`https://example.com/stream`)",
    "fetch(`https://example.com/items/${id}.json`)",
    "fetch(`https://cdn.jsdelivr.net/npm/us-atlas@3.0.1/${name}.json`)",
    "fetch(`https://raw.githubusercontent.com${path}`)",
    "fetch(`https://example.com:${port}/x`)",
    "fetch(`https://user:${pw}@example.com/x`)",
    "fetch(`https://cdn.jsdelivr.net${p}`)",
    "fetch('HTTPS://example.com/x')",
])
def test_an_absolute_event_source_or_template_target_is_an_error(call):
    html = GOOD.replace("fetch(api('/api/items'))", call)
    [err] = _absolute_fetch_errors(html)
    assert "https://cdn.jsdelivr.net/npm/" in err


@pytest.mark.parametrize("call", [
    f"fetch(`{_JSDELIVR_FILE}`)",
    f"new EventSource('{_JSDELIVR_FILE}')",
    "fetch(`https://${host}/data.json`)",
    "new EventSource(`https://${cfg.host}:8080/stream`)",
    "myEventSource('https://example.com/stream')",
    "source.EventSource('https://example.com/stream')",
    "eventSource('https://example.com/stream')",
])
def test_rule_4_passes_jsdelivr_files_unknown_hosts_and_other_functions(call):
    html = GOOD.replace("fetch(api('/api/items'))", call)
    assert _absolute_fetch_errors(html) == []


def test_the_rule_4_error_quotes_the_event_source_call():
    html = _page("new EventSource('https://example.com/stream');")
    [err] = _absolute_fetch_errors(html)
    assert "EventSource('https://example.com/stream" in err


def test_rule_4_lists_every_disallowed_call_once():
    html = _page(
        "fetch('https://example.com/a.json');\n"
        "new EventSource(`https://example.com/stream`);\n"
        "fetch('https://example.com/a.json');\n"
        f"fetch('{_JSDELIVR_FILE}');"
    )
    [err] = _absolute_fetch_errors(html)
    assert "fetch('https://example.com/a.json'), EventSource('https://example.com/stream')." in err
    assert err.count("a.json") == 1
    assert _JSDELIVR_FILE not in err


def test_rule_4_caps_the_list():
    calls = "".join(f"fetch('https://example.com/{i}.json');\n" for i in range(25))
    [err] = _absolute_fetch_errors(_page(calls))
    assert "/19.json'" in err and "/20.json'" not in err
    assert "and 5 more" in err


def test_fullstack_event_source_error_asks_for_a_path_in_api():
    html = _page("new EventSource(api('https://localhost:8000/api/stream'));")
    [err] = _absolute_fetch_errors(html, is_fullstack=True)
    assert "EventSource(api('https://localhost:8000/api/stream'))" in err
    assert "api('/api/items')" in err
    assert "not a full URL" in err


def test_live_check_fails_text_drawn_over_text(monkeypatch):
    """A headline wrapped into the subtitle under it, and a deck's controls
    sat on its footer: both read as broken, so both fail the step."""
    monkeypatch.setattr(html_lint, "lint_html", lambda path, *, cell_sandbox, hosts=(): [
        HtmlFinding(kind="overlap", detail='"Make the first prompt the product" and "A hero for SMB teams"'),
    ])
    check = verify_frontend_live(Path("/tmp/x/index.html"), cell_sandbox=None)
    assert check.status == "failed"
    assert check.verdict.errors == [
        "Loaded in a headless browser, text was drawn over other text: "
        '"Make the first prompt the product" and "A hero for SMB teams"',
    ]
