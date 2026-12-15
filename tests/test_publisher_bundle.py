"""Publishing a multi-file HTML page (ENG-5509): with the `multi_file_artifacts`
setting the page goes with its bundle, every text file scrubbed; without it,
with the files it references, now found in srcset, behind `?query`/`#fragment`
and inside a linked stylesheet."""

from __future__ import annotations

import io
import sys
import zipfile
from pathlib import Path

import pytest

from anton.core.artifacts import bundle as bundle_mod
from anton.publisher import PublishBundleError, _zip_html

posix_only = pytest.mark.skipif(sys.platform == "win32", reason="POSIX symlinks")

FAKE_KEY = "sk-ant-api03-" + "A" * 40


def _zip(page: Path, **kw) -> dict[str, bytes]:
    with zipfile.ZipFile(io.BytesIO(_zip_html(page, **kw))) as zf:
        return {name: zf.read(name) for name in zf.namelist()}


def _write(folder: Path, rel: str, data: str | bytes = "x") -> None:
    path = folder / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data.encode() if isinstance(data, str) else data)


@pytest.fixture
def site(tmp_path: Path) -> Path:
    folder = tmp_path / "deck"
    _write(
        folder, "index.html",
        '<link rel="stylesheet" href="styles/deck.css?v=3">'
        '<img srcset="assets/hero-1x.webp 1x, assets/hero-2x.webp 2x" src="assets/hero-1x.webp">'
        '<img src="assets/logo.svg#mark">'
        '<script src="data/sales.js"></script>',
    )
    _write(folder, "styles/deck.css", "body{background:url('../assets/bg.png')}")
    _write(folder, "assets/hero-1x.webp", b"W1")
    _write(folder, "assets/hero-2x.webp", b"W2")
    _write(folder, "assets/logo.svg", "<svg/>")
    _write(folder, "assets/bg.png", b"PNG")
    _write(folder, "data/sales.js", "window.ARTIFACT_DATA = {};\n")
    _write(folder, "data/sales.json", "{}")
    _write(folder, "metadata.json", "{}")  # an artifact folder the store registered
    return folder


EXPECTED = {
    "index.html", "styles/deck.css", "assets/hero-1x.webp", "assets/hero-2x.webp", "assets/logo.svg",
    "assets/bg.png", "data/sales.js",
}


def test_bundle_publishes_every_allowed_file(site):
    assert set(_zip(site / "index.html", multi_file=True)) == EXPECTED | {"data/sales.json"}


def test_without_the_flag_references_are_found_in_srcset_queries_and_stylesheets(site):
    # data/sales.json is referenced by nothing, so without the bundle it stays home.
    assert set(_zip(site / "index.html")) == EXPECTED


def test_owner_side_internal_and_dot_files_never_go_out(site):
    for rel in (
        ".env", ".git/config.txt", "assets/.secret.json", "metadata.json", "README.md", "prd.md",
        "discovery.json", "observed-data.json", ".published.json", "state.json", "snapshot.json",
        ".revisions/entries/old.html", "backend.py", "notes.docx",
    ):
        _write(site, rel, "owner-secret")
    names = _zip(site / "index.html", multi_file=True)
    assert set(names) == EXPECTED | {"data/sales.json"}
    assert all(b"owner-secret" not in data for data in names.values())


@posix_only
def test_symlinked_files_and_folders_are_not_published(site, tmp_path):
    _write(tmp_path, "outside/secret.json", "OUTSIDE_SECRET")
    (site / "assets" / "leak.json").symlink_to(tmp_path / "outside" / "secret.json")
    (site / "linked").symlink_to(tmp_path / "outside", target_is_directory=True)
    names = _zip(site / "index.html", multi_file=True)
    assert "assets/leak.json" not in names
    assert not any(n.startswith("linked/") for n in names)
    assert all(b"OUTSIDE_SECRET" not in data for data in names.values())


@pytest.mark.parametrize("flag", [True, False])
def test_every_text_file_is_scrubbed(site, monkeypatch, flag):
    monkeypatch.setenv("ANTON_ANTHROPIC_API_KEY", FAKE_KEY)
    _write(site, "data/sales.json", '{"key": "%s"}' % FAKE_KEY)
    _write(site, "data/sales.js", 'window.ARTIFACT_DATA = {"key": "%s"};\n' % FAKE_KEY)
    _write(site, "styles/deck.css", "/* %s */ body{background:url('../assets/bg.png')}" % FAKE_KEY)
    _write(site, "assets/logo.svg", "<svg><!-- %s --></svg>" % FAKE_KEY)
    if not flag:
        (site / "index.html").write_text((site / "index.html").read_text() + '<a href="data/sales.json">d</a>')
    names = _zip(site / "index.html", multi_file=flag)
    for rel in ("data/sales.json", "data/sales.js", "styles/deck.css", "assets/logo.svg"):
        assert FAKE_KEY.encode() not in names[rel], rel
    assert names["assets/bg.png"] == b"PNG"


def test_binary_and_non_utf8_text_keep_their_bytes(site):
    _write(site, "data/latin.csv", "caf\xe9".encode("latin-1"))
    names = _zip(site / "index.html", multi_file=True)
    assert names["data/latin.csv"] == "caf\xe9".encode("latin-1")


def test_a_page_not_named_index_is_published_as_index(site):
    (site / "index.html").rename(site / "report.html")
    _write(site, "index.html", "<h1>other page</h1>")
    names = _zip(site / "report.html", multi_file=True)
    assert b"deck.css" in names["index.html"]
    assert "report.html" not in names


def test_single_file_page_zips_the_same_with_and_without_the_flag(tmp_path):
    _write(tmp_path, "page/index.html", "<h1>Hi</h1>")
    _write(tmp_path, "page/metadata.json", "{}")
    page = tmp_path / "page" / "index.html"
    assert _zip_html(page, multi_file=True) == _zip_html(page)


def test_over_a_cap_is_a_clear_error(site, monkeypatch):
    monkeypatch.setattr(bundle_mod, "MAX_FILES", 3)
    with pytest.raises(PublishBundleError, match="too large to publish"):
        _zip_html(site / "index.html", multi_file=True)


@posix_only
def test_symlinked_page_is_refused_with_the_flag(tmp_path):
    _write(tmp_path, "real/page.html", "<h1>x</h1>")
    _write(tmp_path, "artifact/metadata.json", "{}")
    (tmp_path / "artifact" / "index.html").symlink_to(tmp_path / "real" / "page.html")
    with pytest.raises(PublishBundleError):
        _zip_html(tmp_path / "artifact" / "index.html", multi_file=True)


def test_publish_threads_the_flag(site, monkeypatch):
    import anton.publisher as publisher

    seen = {}

    def fake_zip(path, *, multi_file=False):
        seen["multi_file"] = multi_file
        return b"zip"

    monkeypatch.setattr(publisher, "_zip_html", fake_zip)
    monkeypatch.setattr(publisher, "_post_upload", lambda *a, **k: (200, b'{"md5": "m"}'))
    publisher.publish(site / "index.html", api_key="k", multi_file=True)
    assert seen == {"multi_file": True}


def test_a_loose_page_outside_an_artifact_folder_takes_only_its_references(tmp_path):
    """A page in a plain workspace folder must not publish every data file around it."""
    _write(tmp_path, "work/report.html", '<img src="chart.png">')
    _write(tmp_path, "work/chart.png", b"PNG")
    _write(tmp_path, "work/customers.csv", "name,email\nAna,ana@example.com\n")
    _write(tmp_path, "work/notes.md", "private")
    files = _zip(tmp_path / "work" / "report.html", multi_file=True)
    assert set(files) == {"index.html", "chart.png"}
