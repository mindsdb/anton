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

    def fake_zip(path, *, multi_file=False, policy=None):
        seen["multi_file"] = multi_file
        seen["policy"] = policy
        return b"zip"

    monkeypatch.setattr(publisher, "_zip_html", fake_zip)
    monkeypatch.setattr(publisher, "_post_upload", lambda *a, **k: (200, b'{"md5": "m"}'))
    policy = object()
    publisher.publish(site / "index.html", api_key="k", multi_file=True, policy=policy)
    assert seen == {"multi_file": True, "policy": policy}


def test_a_loose_page_outside_an_artifact_folder_takes_only_its_references(tmp_path):
    """A page in a plain workspace folder must not publish every data file around it."""
    _write(tmp_path, "work/report.html", '<img src="chart.png">')
    _write(tmp_path, "work/chart.png", b"PNG")
    _write(tmp_path, "work/customers.csv", "name,email\nAna,ana@example.com\n")
    _write(tmp_path, "work/notes.md", "private")
    files = _zip(tmp_path / "work" / "report.html", multi_file=True)
    assert set(files) == {"index.html", "chart.png"}


# ── security review of #964 ───────────────────────────────────────────


def test_a_file_that_grows_after_the_listing_stops_the_publish(site, monkeypatch):
    """Review item 1: one read per file, checked against the listing."""
    import anton.publisher as publisher

    real = publisher.bundle_files

    def then_grow(*args, **kw):
        files = real(*args, **kw)
        (site / "assets" / "bg.png").write_bytes(b"PNG" + b"x" * 4096)
        return files

    monkeypatch.setattr(publisher, "bundle_files", then_grow)
    with pytest.raises(PublishBundleError, match="changed after"):
        _zip_html(site / "index.html", multi_file=True)


def test_the_total_cap_holds_while_zipping(site, monkeypatch):
    monkeypatch.setattr(bundle_mod, "MAX_TOTAL_BYTES", 10_000)
    _write(site, "assets/big.png", b"x" * 20_000)
    with pytest.raises(PublishBundleError, match="too large"):
        _zip_html(site / "index.html", multi_file=True)


@pytest.mark.parametrize("ref", [".env", "state.json", "snapshot.json", "metadata.json", ".git/config",
                                 "sub/.secret.json", "prd.md", "Observed-Data.json"])
def test_without_the_flag_owner_side_files_are_never_published(tmp_path, ref):
    """Review item 3: the wider reference scan must not reach owner-side files."""
    folder = tmp_path / "page"
    _write(folder, "index.html",
           f'<link rel="stylesheet" href="s.css"><img srcset="{ref} 1x"><a href="{ref}?x=1">x</a>')
    _write(folder, "s.css", f"body{{background:url('{ref}')}}")
    _write(folder, ref, "SECRET=1")
    files = _zip(folder / "index.html")
    assert set(files) == {"index.html", "s.css"}


def test_without_the_flag_any_utf8_file_is_scrubbed(tmp_path, monkeypatch):
    import anton.publisher as publisher

    folder = tmp_path / "page"
    _write(folder, "index.html", '<a href="notes.log">n</a><img src="a.png">')
    _write(folder, "notes.log", f"key={FAKE_KEY}")
    _write(folder, "a.png", b"\x89PNG\x00\xff")
    files = _zip(folder / "index.html")
    assert FAKE_KEY.encode() not in files["notes.log"]
    assert files["a.png"] == b"\x89PNG\x00\xff"


def test_the_read_policy_is_held_to(site, tmp_path):
    """Review item 6: a folder outside the person's grants is never read."""
    from anton.core.backends.sandbox import CellSandbox

    root = (tmp_path / "grants").resolve()
    grants = {key: root / key for key in ("project_dir", "home_dir", "tmp_dir")}
    for grant in grants.values():
        grant.mkdir(parents=True)
    policy = CellSandbox(**grants, user_name="artist")
    with pytest.raises(PublishBundleError) as refused:
        _zip_html(site / "index.html", multi_file=True, policy=policy)
    assert str(tmp_path) not in str(refused.value)


def test_publish_errors_name_no_absolute_paths(site, monkeypatch):
    monkeypatch.setattr(bundle_mod, "MAX_FILES", 3)
    with pytest.raises(PublishBundleError) as refused:
        _zip_html(site / "index.html", multi_file=True)
    assert str(site) not in str(refused.value)


def test_the_tool_handler_passes_the_session_read_policy():
    import inspect

    import anton.tools as tools

    source = inspect.getsource(tools.handle_publish_or_preview)
    assert source.count("policy=_session_read_policy(session)") == 2


def test_a_session_without_a_real_pool_publishes_without_a_policy():
    """Second review A: a test double or a host without a pool must not fail publishing."""
    from types import SimpleNamespace
    from unittest import mock

    from anton.core.backends.sandbox import CellSandbox
    from anton.tools import _session_read_policy

    assert _session_read_policy(mock.Mock()) is None
    assert _session_read_policy(SimpleNamespace()) is None
    assert _session_read_policy(SimpleNamespace(_scratchpads=None)) is None
    policy = CellSandbox(project_dir=Path("/p"), home_dir=Path("/h"), tmp_dir=Path("/t"), user_name="u")
    pool = SimpleNamespace(cell_sandbox=policy)
    assert _session_read_policy(SimpleNamespace(_scratchpads=pool)) is policy


# ── second review of #964 ─────────────────────────────────────────────

PEM = "-----BEGIN OPENSSH PRIVATE KEY-----\nb3BlbnNzaC1rZXktdjEAAAAABG5vbmUA\n-----END OPENSSH PRIVATE KEY-----\n"
SECRET_FILES = {
    "id_rsa": PEM, "server.pem": PEM, "server.key": PEM, "credentials": "[default]\naws_secret_access_key = wJalrXUtn\n",
    "credentials.json": '{"db_password": "hunter2"}', "app.sqlite": b"SQLite format 3\x00hunter2",
    "app.db": b"SQLite format 3\x00hunter2", "secret.bin": b"\xff\xfeAKIAIOSFODNN7EXAMPLE",
    "secrets.json": "{}", "gcp.key.json": "{}", "service-account.json": "{}", "store.jks": b"\xfe\xed",
    "cert.p12": b"\x30\x82", "prod.env": "A=1",
}


@pytest.mark.parametrize("multi_file", [False, True])
@pytest.mark.parametrize("name", sorted(SECRET_FILES))
def test_secret_named_files_are_never_published(tmp_path, name, multi_file):
    """Second review B: every reference source, flag on or off."""
    folder = tmp_path / "art"
    _write(folder, "metadata.json", "{}")
    _write(folder, "index.html",
           f'<a href="{name}">a</a><img srcset="{name} 1x"><a href="{name}?v=1">b</a>'
           '<link rel="stylesheet" href="s.css">')
    _write(folder, "s.css", f"body{{background:url('{name}')}}")
    _write(folder, name, SECRET_FILES[name])
    files = _zip(folder / "index.html", multi_file=multi_file)
    assert name not in files
    assert set(files) == {"index.html", "s.css"}


def test_wider_reference_sources_take_only_media_types(tmp_path):
    folder = tmp_path / "page"
    _write(folder, "index.html",
           '<img srcset="a.png 1x, tool.py 2x"><a href="clip.mp4?t=3">v</a><a href="run.sh#x">s</a>'
           '<link rel="stylesheet" href="s.css">')
    _write(folder, "s.css", "@font-face{src:url('f.ttf')} body{background:url('bg.exe')}")
    for name in ("a.png", "tool.py", "clip.mp4", "run.sh", "f.ttf", "bg.exe"):
        _write(folder, name, b"x")
    assert set(_zip(folder / "index.html")) == {"index.html", "s.css", "a.png", "clip.mp4", "f.ttf"}


def test_a_plain_reference_keeps_its_old_reach(tmp_path):
    """References the old patterns found are not narrowed by the media list."""
    folder = tmp_path / "page"
    _write(folder, "index.html", '<script src="app.py"></script><a href="report.xyz">r</a>')
    _write(folder, "app.py", "print(1)")
    _write(folder, "report.xyz", "data")
    assert set(_zip(folder / "index.html")) == {"index.html", "app.py", "report.xyz"}


@pytest.mark.parametrize("multi_file", [False, True])
def test_key_material_in_published_text_is_redacted(tmp_path, multi_file):
    folder = tmp_path / "art"
    _write(folder, "metadata.json", "{}")
    _write(folder, "index.html", '<script src="data/conf.js"></script><a href="notes.txt">n</a>')
    _write(folder, "data/conf.js", f"const k = `{PEM}`; const id = 'AKIAIOSFODNN7EXAMPLE';")
    _write(folder, "notes.txt", "aws_secret_access_key = wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY\n")
    files = _zip(folder / "index.html", multi_file=multi_file)
    blob = b"".join(files.values())
    for leak in (b"b3BlbnNzaC1", b"PRIVATE KEY-----\nb3", b"AKIAIOSFODNN7EXAMPLE", b"wJalrXUtn"):
        assert leak not in blob


# ── third review of #964 ──────────────────────────────────────────────

# Built at run time so the source holds no token-shaped literal.
FAKE_GH = "ghp" + "_" + "abcdefghijklmnopqrstuvwxyz0123456789"
FAKE_STRIPE = "sk" + "_live_" + "abcdefghijklmnopqrstuvwx"


@pytest.mark.parametrize("multi_file", [False, True])
def test_tokens_in_ordinary_files_are_redacted_and_code_is_kept(tmp_path, multi_file):
    folder = tmp_path / "art"
    _write(folder, "metadata.json", "{}")
    vendor = 'var PEM="-----BEGIN RSA PRIVATE KEY-----";function parse(k){return k.indexOf(PEM)}\nwindow.app=1;'
    ui = 'label.textContent="aws_secret_access_key: "+v;'
    _write(folder, "index.html",
           '<script src="vendor.js"></script><script src="ui.js"></script><script src="data/cfg.js"></script>')
    _write(folder, "vendor.js", vendor)
    _write(folder, "ui.js", ui)
    _write(folder, "data/cfg.js",
           'window.CFG={"gh":"' + FAKE_GH + '","s":"' + FAKE_STRIPE + '"};')
    files = _zip(folder / "index.html", multi_file=multi_file)
    assert files["vendor.js"].decode() == vendor
    assert files["ui.js"].decode() == ui
    assert b"ghp_abc" not in files["data/cfg.js"] and b"sk_live_abc" not in files["data/cfg.js"]


@pytest.mark.parametrize("multi_file", [False, True])
@pytest.mark.parametrize("name", ["tokens.json", "firebase-adminsdk.json", "auth.json", "passwords.csv"])
def test_third_review_secret_files_are_never_published(tmp_path, name, multi_file):
    folder = tmp_path / "art"
    _write(folder, "metadata.json", "{}")
    _write(folder, "index.html", f'<a href="{name}">x</a>')
    _write(folder, name, '{"github_token":"' + FAKE_GH + '"}')
    assert name not in _zip(folder / "index.html", multi_file=multi_file)


def test_secrets_js_and_secret_santa_are_published(tmp_path):
    folder = tmp_path / "art"
    _write(folder, "metadata.json", "{}")
    _write(folder, "index.html", '<script src="secrets.js"></script><a href="secret-santa.html">s</a>')
    _write(folder, "secrets.js", "window.reveal = () => 1;")
    _write(folder, "secret-santa.html", "<p>draw</p>")
    for multi_file in (False, True):
        assert {"secrets.js", "secret-santa.html"} <= set(_zip(folder / "index.html", multi_file=multi_file))


# ── final review of #964: code is scrubbed by shape only ──────────────

CODE_SNIPPETS = [
    'var a=function(r){return{idToken:r?.idToken?.secret||"",idTokenClaims:r.c}};',
    'const s={idToken:r?.idToken?.secret||"",n:1};',
    "const p=new URLSearchParams({access_token:accessTokenValueVariable});",
    'const cfg={accessToken:data?.token||"",user:u};',
    "const headers={Authorization:`Bearer ${token}`};",
    'let refreshToken=localStorage.getItem("rt")||null;',
    "const o={client_secret:cfg.clientSecret,token:null,refresh_token:undefined};",
    'if(e.token_type==="Bearer"){f()}',
]


def _node_check(tmp_path, name, text):
    import shutil
    import subprocess

    if shutil.which("node") is None:
        return
    path = tmp_path / name
    path.write_text(text)
    assert subprocess.run(["node", "--check", str(path)], capture_output=True).returncode == 0, text


@pytest.mark.parametrize("multi_file", [False, True])
@pytest.mark.parametrize("snippet", CODE_SNIPPETS)
def test_code_publishes_unchanged(tmp_path, snippet, multi_file):
    folder = tmp_path / "art"
    _write(folder, "metadata.json", "{}")
    _write(folder, "index.html", f'<script>{snippet}</script><script src="app.js"></script>')
    _write(folder, "app.js", snippet)
    files = _zip(folder / "index.html", multi_file=multi_file)
    assert files["app.js"].decode() == snippet
    assert files["index.html"].decode() == f'<script>{snippet}</script><script src="app.js"></script>'
    _node_check(tmp_path, "check.mjs", files["app.js"].decode())


@pytest.mark.parametrize("multi_file", [False, True])
def test_token_shapes_in_code_and_data_are_still_redacted(tmp_path, multi_file):
    folder = tmp_path / "art"
    _write(folder, "metadata.json", "{}")
    jwt = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U"
    _write(folder, "index.html", '<script src="app.js"></script><a href="data/tokens-data.json">d</a>'
           '<a href="notes.txt">n</a>')
    _write(folder, "app.js", f'const t="{FAKE_GH}";const s="{FAKE_STRIPE}";const j="{jwt}";')
    _write(folder, "data/tokens-data.json", f'{{"gh":"{FAKE_GH}"}}')
    _write(folder, "notes.txt", "access_token: abcdefghijklmnopqrstuvwxyz0123456789")
    files = _zip(folder / "index.html", multi_file=multi_file)
    app = files["app.js"].decode()
    assert FAKE_GH not in app and FAKE_STRIPE not in app and jwt not in app
    assert "data/tokens-data.json" not in files  # *tokens*.json is a secret name
    assert b"abcdefghijklmnopqrstuvwxyz0123456789" not in files["notes.txt"]  # key-named rule on data


def test_tokens_json_is_never_published_and_its_tokens_never_leak(tmp_path):
    folder = tmp_path / "art"
    _write(folder, "metadata.json", "{}")
    _write(folder, "index.html", '<a href="tokens.json">t</a>')
    _write(folder, "tokens.json", f'{{"github_token":"{FAKE_GH}","stripe":"{FAKE_STRIPE}"}}')
    for multi_file in (False, True):
        files = _zip(folder / "index.html", multi_file=multi_file)
        assert "tokens.json" not in files
        assert all(FAKE_GH.encode() not in data for data in files.values())
