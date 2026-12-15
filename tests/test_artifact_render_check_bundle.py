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


def test_over_the_cap_is_unverified_not_failed(site, sent, monkeypatch):
    monkeypatch.setattr(render_check, "MAX_PAGE_BYTES", 200)
    _write(site, "assets/big.png", b"x" * 150)
    page = _write(site, "index.html", '<html><body><img src="assets/big.png"></body></html>')
    outcome = check_file(page, cell_sandbox=None)
    assert isinstance(outcome, RenderCheckUnavailable)
    assert outcome.status == "unverified"
    assert "page and its files are over" in outcome.reason
    assert sent == []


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
