"""The render check sends a page with the files of its bundle inlined (ENG-5509)."""

from __future__ import annotations

import base64
import sys
from pathlib import Path

import pytest

from anton.core.artifacts import render_check
from anton.core.artifacts.render_check import RenderCheckUnavailable, check_file
from anton.core.backends.sandbox import CellSandbox

posix_only = pytest.mark.skipif(sys.platform == "win32", reason="links differ on Windows")

PNG = b"\x89PNG\r\n\x1a\nfake"


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _write(folder: Path, rel: str, data: bytes | str) -> Path:
    path = folder / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data.encode() if isinstance(data, str) else data)
    return path


@pytest.fixture
def sent(monkeypatch):
    """The HTML `check_file` hands to the service."""
    captured: list[str] = []

    def fake_check_html(html, **_kwargs):
        captured.append(html)
        return RenderCheckUnavailable(reason="captured")

    monkeypatch.setattr(render_check, "check_html", fake_check_html)
    return captured


@pytest.fixture
def site(tmp_path: Path) -> Path:
    folder = tmp_path / "deck"
    _write(folder, "assets/logo.png", PNG)
    _write(folder, "assets/hero.webp", b"WEBP")
    _write(folder, "assets/bg.svg", "<svg xmlns='http://www.w3.org/2000/svg'/>")
    _write(folder, "styles/deck.css", "body{background:url('../assets/bg.svg')}h1{color:red}")
    _write(folder, "data/observed.js", 'window.ARTIFACT_DATA = {"a":"\\u003c/script>"};\n')
    _write(folder, "scripts/app.js", "console.log('</script>');")
    return folder


def test_in_bundle_files_are_inlined(site, sent):
    page = _write(site, "index.html", (
        "<!doctype html><html><head>"
        '<link rel="stylesheet" href="styles/deck.css?v=2">'
        '<script src="data/observed.js" data-cowork-observed></script>'
        '<script type="module" src="./scripts/app.js"></script>'
        "<style>.hero{background-image:url(assets/hero.webp)}</style>"
        "</head><body>"
        '<img src="assets/logo.png#x" alt="logo">'
        '<picture><source srcset="assets/hero.webp 1x, assets/logo.png 2x"></picture>'
        "<img srcset='assets/logo.png 480w'>"
        '<div style="background:url(&quot;assets/logo.png&quot;)"></div>'
        "</body></html>"
    ))
    outcome = check_file(page, cell_sandbox=None)
    assert outcome.reason == "captured"
    html = sent[0]
    png_uri = f"data:image/png;base64,{_b64(PNG)}"
    webp_uri = f"data:image/webp;base64,{_b64(b'WEBP')}"
    svg = (site / "assets/bg.svg").read_bytes()
    assert f'<img src="{png_uri}" alt="logo">' in html
    assert f'srcset="{webp_uri} 1x, {png_uri} 2x"' in html
    assert f'srcset="{png_uri} 480w"' in html
    assert f"background:url({png_uri})" in html
    assert f".hero{{background-image:url({webp_uri})}}" in html
    # The stylesheet becomes a style block, its url() resolved from styles/.
    assert f"<style>body{{background:url(data:image/svg+xml;base64,{_b64(svg)})}}h1{{color:red}}</style>" in html
    assert "<link" not in html
    # Scripts become inline scripts, attributes kept, src dropped, closers escaped.
    assert '<script data-cowork-observed>window.ARTIFACT_DATA = {"a":"\\u003c/script>"};\n</script>' in html
    assert "<script type=\"module\">console.log('<\\/script>');</script>" in html
    for ref in ("assets/", "styles/", "data/observed.js", "scripts/app.js"):
        assert ref not in html


def test_page_without_siblings_is_sent_unchanged(tmp_path, sent):
    text = (
        "<!doctype html><html><head><style>p{color:red}</style>"
        "<script>const x = '<img src=\"a.png\">';</script></head>"
        '<body><img src="https://example.com/a.png"><img src="data:image/png;base64,AA=="> '
        '<a href="other.html">x</a><img src="missing.png"></body></html>'
    )
    page = _write(tmp_path, "index.html", text)
    check_file(page, cell_sandbox=None)
    assert sent == [text]


def test_refs_outside_the_bundle_are_left_for_the_check_to_report(tmp_path, sent):
    folder = tmp_path / "artifact"
    _write(tmp_path, "outside.png", PNG)
    _write(folder, ".env.js", "SECRET=1")
    _write(folder, "metadata.json", "{}")
    _write(folder, "prd.md", "# brief")
    _write(folder, "backend.py", "x")
    text = (
        '<html><body><img src="../outside.png"><img src="/etc/passwd">'
        '<script src=".env.js"></script><script src="metadata.json"></script>'
        '<img src="backend.py"><img src="assets/../../outside.png"></body></html>'
    )
    page = _write(folder, "index.html", text)
    check_file(page, cell_sandbox=None)
    assert sent == [text]


@posix_only
def test_a_symlinked_asset_is_not_inlined(tmp_path, sent):
    folder = tmp_path / "artifact"
    secret = _write(tmp_path, "secret.png", b"TOP SECRET")
    (folder / "assets").mkdir(parents=True)
    (folder / "assets" / "leak.png").symlink_to(secret)
    (folder / "linked").symlink_to(tmp_path, target_is_directory=True)
    text = '<html><body><img src="assets/leak.png"><img src="linked/secret.png"></body></html>'
    page = _write(folder, "index.html", text)
    check_file(page, cell_sandbox=None)
    assert sent == [text]
    assert _b64(b"TOP SECRET") not in sent[0]


def test_an_oversized_file_is_left_for_the_check_to_report(site, sent, monkeypatch):
    """Review item 8: one big sibling must not turn the whole check off. It stays
    a reference (the service reports it as a separate file); the rest is inlined."""
    monkeypatch.setattr(render_check, "MAX_PAGE_BYTES", 400)
    _write(site, "assets/big.png", b"x" * 1000)
    page = _write(
        site, "index.html", '<html><body><img src="assets/big.png"><img src="assets/hero.webp"></body></html>',
    )
    check_file(page, cell_sandbox=None)
    assert len(sent) == 1
    assert 'src="assets/big.png"' in sent[0]
    assert _b64(b"WEBP") in sent[0]
    assert len(sent[0].encode()) <= 400


def test_a_page_itself_over_the_cap_is_still_unverified(tmp_path, sent, monkeypatch):
    monkeypatch.setattr(render_check, "MAX_PAGE_BYTES", 100)
    page = _write(tmp_path / "a", "index.html", "<p>" + "x" * 200)
    outcome = check_file(page, cell_sandbox=None)
    assert isinstance(outcome, RenderCheckUnavailable) and outcome.status == "unverified"
    assert sent == []


@pytest.mark.parametrize(
    "tail",
    [
        "<script" * 40_000,
        "<style>" * 40_000,
        "<!--" + "<script>" * 30_000,
        '<img src="' + "<a " * 60_000,
        "<style>" + "url(" * 60_000,
        '<div style="' + "url(" * 60_000 + '">',
        "<" * 200_000,
    ],
)
def test_adversarial_pages_are_inlined_in_linear_time(site, sent, tail):
    """Review item 4: unclosed openers must not make the scan quadratic."""
    import time

    page = _write(site, "index.html", '<html><body><img src="assets/logo.png">' + tail)
    started = time.monotonic()
    check_file(page, cell_sandbox=None)
    assert time.monotonic() - started < 1.5
    assert len(sent) == 1


def test_inlining_stops_at_its_time_budget(site, sent, monkeypatch):
    monkeypatch.setattr(render_check, "INLINE_TIME_BUDGET_S", -1.0)
    html = '<html><body><img src="assets/logo.png"></body></html>'
    page = _write(site, "index.html", html)
    check_file(page, cell_sandbox=None)
    assert sent == [html]


def test_inlined_text_files_are_scrubbed(site, sent):
    """Review item 9: siblings leave this process scrubbed like page text."""
    jwt = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U"
    _write(site, "data/observed.js", f'window.ARTIFACT_DATA = {{"token": "{jwt}"}};\n')
    _write(site, "styles/deck.css", f"/* {jwt} */ h1{{color:red}}")
    page = _write(
        site, "index.html",
        '<html><head><link rel="stylesheet" href="styles/deck.css"></head>'
        '<body><script src="data/observed.js"></script></body></html>',
    )
    check_file(page, cell_sandbox=None)
    assert jwt not in sent[0]
    assert "color:red" in sent[0] and "window.ARTIFACT_DATA" in sent[0]


def test_inlines_under_a_policy_only_inside_the_grants(tmp_path, sent):
    root = tmp_path.resolve()
    grants = {key: root / key for key in ("project_dir", "home_dir", "tmp_dir")}
    for grant in grants.values():
        grant.mkdir()
    policy = CellSandbox(**grants, user_name="artist")
    folder = grants["project_dir"] / "artifact"
    _write(folder, "assets/logo.png", PNG)
    page = _write(folder, "index.html", '<html><body><img src="assets/logo.png"></body></html>')
    check_file(page, cell_sandbox=policy)
    assert f"data:image/png;base64,{_b64(PNG)}" in sent[0]


def test_works_with_the_flag_off(site, sent, monkeypatch):
    monkeypatch.delenv("ANTON_MULTI_FILE_ARTIFACTS", raising=False)
    page = _write(site, "index.html", '<html><body><img src="assets/logo.png"></body></html>')
    check_file(page, cell_sandbox=None)
    assert "assets/logo.png" not in sent[0]


def test_inlined_key_material_is_redacted(site, sent):
    """Second review B: PEM blocks and AWS secrets never leave in an inlined file."""
    pem = "-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEAu1SU1LfVLPHCozMxH2Mo4lgO\n-----END RSA PRIVATE KEY-----"
    _write(site, "data/observed.js", f"window.ARTIFACT_DATA = {{\"k\": {pem!r}, \"id\": \"AKIAIOSFODNN7EXAMPLE\"}};\n")
    page = _write(site, "index.html", '<html><body><script src="data/observed.js"></script></body></html>')
    check_file(page, cell_sandbox=None)
    assert "MIIEowIBAAKCAQEA" not in sent[0] and "AKIAIOSFODNN7EXAMPLE" not in sent[0]


def test_a_page_loading_node_modules_is_reported_not_silently_inlined(site, sent):
    """Third review 5: dependency folders never ship, so the check sees the reference
    as written and reports it (separate_file) instead of passing a page that would
    lose the file when published."""
    _write(site, "node_modules/lib/x.js", "window.X = 1;")
    page = _write(site, "index.html", '<html><body><script src="node_modules/lib/x.js"></script></body></html>')
    check_file(page, cell_sandbox=None)
    assert 'src="node_modules/lib/x.js"' in sent[0] and "window.X" not in sent[0]


def test_inlined_scripts_are_scrubbed_by_shape_only(site, sent):
    """Final review: a key-named expression in a script is code, not a secret."""
    code = 'const s={idToken:r?.idToken?.secret||"",n:1};const p=new URLSearchParams({access_token:v});'
    _write(site, "scripts/app.js", code)
    page = _write(site, "index.html", '<html><body><script src="scripts/app.js"></script></body></html>')
    check_file(page, cell_sandbox=None)
    assert code in sent[0]
