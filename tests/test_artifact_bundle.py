"""The HTML artifact bundle (ENG-5509): which files of a folder travel with its page."""

from __future__ import annotations

import hashlib
import io
import os
import sys
import zipfile
from pathlib import Path

import pytest

from anton.core.artifacts import bundle as bundle_mod
from anton.core.artifacts.bundle import (
    BundleError,
    BundleRefused,
    BundleTooLarge,
    bundle_files,
    is_bundle_path,
    media_type_for,
    multi_file_artifacts_enabled,
    read_bundle_file,
    write_bundle_zip,
)
from anton.core.backends.sandbox import CellSandbox

posix_only = pytest.mark.skipif(sys.platform == "win32", reason="links and modes differ on Windows")


def _write(folder: Path, rel: str, data: bytes | str = b"x") -> Path:
    path = folder / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, str):
        data = data.encode()
    path.write_bytes(data)
    return path


@pytest.fixture
def site(tmp_path: Path) -> Path:
    folder = tmp_path / "artifact"
    _write(folder, "index.html", "<img src='assets/logo.png'>")
    _write(folder, "assets/logo.png", b"\x89PNG")
    _write(folder, "styles/site.css", "body{}")
    _write(folder, "data/observed.json", "{}")
    _write(folder, "data/observed.js", "window.ARTIFACT_DATA = {};\n")
    return folder


# ── the path rules ────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "path",
    [
        "index.html", "assets/logo.png", "data/observed.js", "styles/a.b.css", "Fonts/X.WOFF2",
        "deep/er/still/ok.svg", "notes.md", "rows.csv",
    ],
)
def test_bundle_paths_accepted(path):
    assert is_bundle_path(path)


@pytest.mark.parametrize(
    "path",
    [
        "", "/etc/passwd.txt", "../x.html", "a/../b.html", "./index.html", "a//b.css", "a/./b.css",
        "a\\b.css", "C:/x.css", "c:x.css", "a\x00.css", "a\nb.css", "a\x7f.css", "assets/",
        ".env", ".env.js", "assets/.hidden.png", ".git/config.txt", "node/.cache/x.js",
        "backend.py", "app.exe", "x.html.py", "x", "secret.pem", "trailing.css.", "space.css ",
        # anton's own files, at the top of the folder, in any case
        "metadata.json", "README.md", "Readme.MD", "prd.md", "spec.md", "openapi.json", "discovery.json",
        "observed-data.json", "presentation-program.js", "state.json", "snapshot.json",
        ".published.json", ".revisions/r1/index.html", "__pycache__/x.js",
    ],
)
def test_bundle_paths_refused(path):
    assert not is_bundle_path(path)


def test_internal_names_below_the_top_are_content():
    assert is_bundle_path("docs/README.md")
    assert is_bundle_path("data/state.json")


def test_media_types():
    assert media_type_for("a/b.HTML") == "text/html"
    assert media_type_for("x.js") == "text/javascript"
    assert media_type_for("x.svg") == "image/svg+xml"
    assert media_type_for("x.woff2") == "font/woff2"
    assert media_type_for("x.bin") == "application/octet-stream"


# ── listing ───────────────────────────────────────────────────────────


def test_lists_primary_first_then_sorted(site):
    files = bundle_files(site, primary="index.html")
    assert [f.path for f in files] == [
        "index.html", "assets/logo.png", "data/observed.js", "data/observed.json", "styles/site.css",
    ]
    logo = files[1]
    assert logo.size == 4
    assert logo.sha256 == hashlib.sha256(b"\x89PNG").hexdigest()
    assert logo.media_type == "image/png"


def test_single_file_page_is_a_bundle_of_one(tmp_path):
    _write(tmp_path, "index.html", "<p>hi")
    _write(tmp_path, "metadata.json", "{}")
    _write(tmp_path, "README.md", "# r")
    assert [f.path for f in bundle_files(tmp_path, primary="index.html")] == ["index.html"]


def test_dot_files_internal_files_and_off_list_suffixes_are_left_out(site):
    for rel in (
        ".env", ".git/HEAD.txt", "assets/.secret.json", ".revisions/r1/index.html", ".published.json",
        "metadata.json", "README.md", "prd.md", "discovery.json", "observed-data.json",
        "presentation-program.js", "state.json", "snapshot.json", "backend.py", "key.pem",
        "__pycache__/m.js", "notes.docx",
    ):
        _write(site, rel, "SECRET")
    paths = [f.path for f in bundle_files(site, primary="index.html")]
    assert paths == ["index.html", "assets/logo.png", "data/observed.js", "data/observed.json", "styles/site.css"]


@posix_only
def test_symlinked_file_is_never_listed_or_read(site, tmp_path):
    outside = _write(tmp_path, "outside/secret.txt", "TOP SECRET")
    (site / "assets" / "leak.txt").symlink_to(outside)
    assert "assets/leak.txt" not in [f.path for f in bundle_files(site, primary="index.html")]
    with pytest.raises(OSError):
        read_bundle_file(site, "assets/leak.txt")


@posix_only
def test_symlinked_folder_is_never_walked_or_read(site, tmp_path):
    outside = tmp_path / "outside"
    _write(outside, "notes.txt", "TOP SECRET")
    (site / "linked").symlink_to(outside, target_is_directory=True)
    assert not any(f.path.startswith("linked/") for f in bundle_files(site, primary="index.html"))
    with pytest.raises(OSError):
        read_bundle_file(site, "linked/notes.txt")


@posix_only
def test_symlinked_primary_is_refused(tmp_path):
    folder = tmp_path / "a"
    folder.mkdir()
    target = _write(tmp_path, "real.html", "<p>")
    (folder / "index.html").symlink_to(target)
    with pytest.raises(BundleRefused):
        bundle_files(folder, primary="index.html")


@posix_only
def test_hard_linked_file_is_left_out(site, tmp_path):
    other = _write(tmp_path, "someone-elses.txt", "theirs")
    os.link(other, site / "hard.txt")
    assert "hard.txt" not in [f.path for f in bundle_files(site, primary="index.html")]


@posix_only
def test_fifo_is_left_out(site):
    os.mkfifo(site / "pipe.txt")
    assert "pipe.txt" not in [f.path for f in bundle_files(site, primary="index.html")]


def test_missing_or_bad_primary_is_refused(site):
    with pytest.raises(BundleRefused):
        bundle_files(site, primary="missing.html")
    with pytest.raises(BundleRefused):
        bundle_files(site, primary="../index.html")
    with pytest.raises(BundleRefused):
        bundle_files(site, primary="metadata.json")


def test_one_file_over_the_cap_raises(site, monkeypatch):
    monkeypatch.setattr(bundle_mod, "MAX_FILE_BYTES", 10)
    _write(site, "assets/big.png", b"x" * 11)
    with pytest.raises(BundleTooLarge):
        bundle_files(site, primary="index.html")


def test_total_over_the_cap_raises(site, monkeypatch):
    monkeypatch.setattr(bundle_mod, "MAX_TOTAL_BYTES", 40)
    _write(site, "assets/a.png", b"x" * 30)
    with pytest.raises(BundleTooLarge):
        bundle_files(site, primary="index.html")


def test_file_count_over_the_cap_raises(site, monkeypatch):
    monkeypatch.setattr(bundle_mod, "MAX_FILES", 5)
    _write(site, "assets/sixth.png")
    with pytest.raises(BundleTooLarge):
        bundle_files(site, primary="index.html")


def test_too_large_is_a_bundle_error(site, monkeypatch):
    monkeypatch.setattr(bundle_mod, "MAX_FILES", 1)
    with pytest.raises(BundleError):
        bundle_files(site, primary="index.html")


def test_policy_refuses_a_folder_outside_the_grants(site, tmp_path):
    root = (tmp_path / "grants").resolve()
    grants = {key: root / key for key in ("project_dir", "home_dir", "tmp_dir")}
    for grant in grants.values():
        grant.mkdir(parents=True)
    policy = CellSandbox(**grants, user_name="artist")
    with pytest.raises(BundleRefused):
        bundle_files(site, primary="index.html", policy=policy)
    inside = grants["project_dir"] / "artifact"
    _write(inside, "index.html", "<p>")
    _write(inside, "assets/a.png", b"a")
    assert [f.path for f in bundle_files(inside, primary="index.html", policy=policy)] == [
        "index.html", "assets/a.png",
    ]
    assert read_bundle_file(inside, "assets/a.png", policy=policy) == b"a"


# ── reading ───────────────────────────────────────────────────────────


@pytest.mark.parametrize("rel", ["../outside.txt", "/etc/hosts.txt", ".env", "metadata.json", "a\\b.css"])
def test_read_refuses_paths_off_the_rules(site, rel):
    with pytest.raises(BundleRefused):
        read_bundle_file(site, rel)


def test_read_respects_the_limit(site):
    assert read_bundle_file(site, "styles/site.css") == b"body{}"
    with pytest.raises(BundleTooLarge):
        read_bundle_file(site, "styles/site.css", limit=3)


def test_read_missing_file_is_an_os_error(site):
    with pytest.raises(FileNotFoundError):
        read_bundle_file(site, "assets/none.png")


# ── the zip ───────────────────────────────────────────────────────────


def test_zip_is_deterministic_and_named_from_the_bundle(site):
    first, second = io.BytesIO(), io.BytesIO()
    files = write_bundle_zip(site, first, primary="index.html")
    os.utime(site / "styles" / "site.css", (1_000_000, 1_000_000))
    write_bundle_zip(site, second, primary="index.html")
    assert first.getvalue() == second.getvalue()
    with zipfile.ZipFile(io.BytesIO(first.getvalue())) as zf:
        infos = zf.infolist()
        assert [i.filename for i in infos] == sorted(f.path for f in files)
        for info in infos:
            assert info.date_time == (1980, 1, 1, 0, 0, 0)
            assert (info.external_attr >> 16) & 0o777 == 0o644
            assert is_bundle_path(info.filename)
        assert zf.read("assets/logo.png") == b"\x89PNG"


def test_zip_leaves_out_what_the_bundle_leaves_out(site):
    _write(site, ".env", "KEY=1")
    _write(site, "metadata.json", "{}")
    out = io.BytesIO()
    write_bundle_zip(site, out, primary="index.html")
    names = zipfile.ZipFile(io.BytesIO(out.getvalue())).namelist()
    assert ".env" not in names and "metadata.json" not in names


def test_zip_over_a_cap_writes_nothing(site, monkeypatch):
    monkeypatch.setattr(bundle_mod, "MAX_FILES", 2)
    out = io.BytesIO()
    with pytest.raises(BundleTooLarge):
        write_bundle_zip(site, out, primary="index.html")
    assert out.getvalue() == b""


# ── the flag ──────────────────────────────────────────────────────────


def test_flag_reads_from_settings_or_session():
    from types import SimpleNamespace

    from anton.config.settings import AntonSettings

    assert AntonSettings.model_fields["multi_file_artifacts"].default is False
    assert multi_file_artifacts_enabled(SimpleNamespace(multi_file_artifacts=True))
    assert multi_file_artifacts_enabled(SimpleNamespace(_settings=SimpleNamespace(multi_file_artifacts=True)))
    assert not multi_file_artifacts_enabled(SimpleNamespace(_settings=None))
    assert not multi_file_artifacts_enabled(object())


def test_flag_from_the_environment(monkeypatch):
    from anton.config.settings import AntonSettings

    monkeypatch.setenv("ANTON_MULTI_FILE_ARTIFACTS", "true")
    assert AntonSettings(_env_file=None).multi_file_artifacts is True


# ── security review of #964 ───────────────────────────────────────────


@posix_only
def test_an_artifact_folder_that_is_a_link_is_refused(site, tmp_path):
    """Review item 5: the folder itself is opened no-follow, never resolved."""
    _write(site, "creds.json", '{"k": 1}')
    linked = tmp_path / "linked-artifact"
    linked.symlink_to(site, target_is_directory=True)
    with pytest.raises(BundleRefused):
        bundle_files(linked, primary="index.html")
    with pytest.raises(OSError):
        read_bundle_file(linked, "creds.json")
    out = io.BytesIO()
    with pytest.raises(BundleRefused):
        write_bundle_zip(linked, out, primary="index.html")


def test_folders_past_the_depth_limit_refuse_the_listing(site, monkeypatch):
    """Review item 12: never a silently partial bundle."""
    monkeypatch.setattr(bundle_mod, "MAX_DEPTH", 2)
    _write(site, "a/b/c/deep.png")
    with pytest.raises(BundleTooLarge):
        bundle_files(site, primary="index.html")


def test_the_walk_stops_once_past_the_file_cap(site, monkeypatch):
    monkeypatch.setattr(bundle_mod, "MAX_FILES", 3)
    seen = []
    real = bundle_mod._walk_fd

    def counting(*args, **kw):
        for rel in real(*args, **kw):
            seen.append(rel)
            yield rel

    monkeypatch.setattr(bundle_mod, "_walk_fd", counting)
    for i in range(50):
        _write(site, f"many/{i:02}.png")
    with pytest.raises(BundleTooLarge):
        bundle_files(site, primary="index.html")
    assert len(set(seen)) <= 4  # recursion yields through each level


@pytest.mark.parametrize(
    "path",
    [
        "a‮gnp.js", "zero​width.css", "bom﻿.css", "assets/⁦x.png",
        "CON.css", "con", "nul.txt", "assets/Aux.png", "COM1.js", "lpt9.json", "prn.tar.css",
    ],
)
def test_invisible_characters_and_reserved_names_are_refused(path):
    assert not is_bundle_path(path)


def test_names_that_only_start_like_reserved_ones_are_fine():
    assert is_bundle_path("console.css") and is_bundle_path("com10.js") and is_bundle_path("auxiliary.png")


def test_a_file_that_changes_after_the_listing_is_never_zipped(site, monkeypatch):
    """Review item 1: the bytes zipped are the bytes the caps were checked on."""
    real = bundle_mod.bundle_files

    def then_grow(*args, **kw):
        files = real(*args, **kw)
        (site / "assets" / "logo.png").write_bytes(b"\x89PNG" + b"x" * 1000)
        return files

    monkeypatch.setattr(bundle_mod, "bundle_files", then_grow)
    with pytest.raises(BundleError):
        write_bundle_zip(site, io.BytesIO(), primary="index.html")


def test_iter_bundle_yields_each_file_once_with_its_bytes(site):
    files = bundle_files(site, primary="index.html")
    got = list(bundle_mod.iter_bundle(site, files))
    assert [f.path for f, _ in got] == [f.path for f in files]
    assert all(hashlib.sha256(data).hexdigest() == f.sha256 for f, data in got)


def test_error_messages_carry_no_absolute_paths(site, tmp_path):
    root = (tmp_path / "grants").resolve()
    grants = {key: root / key for key in ("project_dir", "home_dir", "tmp_dir")}
    for grant in grants.values():
        grant.mkdir(parents=True)
    with pytest.raises(BundleRefused) as refused:
        bundle_files(site, primary="index.html", policy=CellSandbox(**grants, user_name="artist"))
    assert str(tmp_path) not in str(refused.value)


# ── second review of #964 ─────────────────────────────────────────────


@pytest.mark.parametrize(
    "name",
    [
        "id_rsa", "ID_RSA.pub", "id_ed25519", "id_ecdsa.txt", "server.pem", "server.KEY", "cert.p12", "cert.pfx",
        "cert.crt", "store.jks", "app.keystore", "app.sqlite", "app.sqlite3", "app.db", "prod.env", ".env.local",
        "credentials", "credentials.json", "Credentials.CSV", "secrets.json", "secret.bin", "secret.txt",
        "gcp.key.json", "service-account-prod.json", "service_account.json", ".npmrc", ".pypirc", ".netrc",
        ".htpasswd", "htpasswd", "Makefile", "LICENSE",
    ],
)
def test_secret_names_are_refused_everywhere(name):
    from anton.core.artifacts.bundle import is_reference_path, is_secret_name

    assert is_secret_name(name)
    assert not is_bundle_path(name) and not is_bundle_path(f"assets/{name}")
    assert not is_reference_path(name)


@pytest.mark.parametrize("name", ["logo.png", "keynote.css", "monkey.json", "data/sales.json", "identity.svg"])
def test_ordinary_names_are_not_secret_names(name):
    from anton.core.artifacts.bundle import is_secret_name

    assert not is_secret_name(name)
    assert is_bundle_path(name)


def test_secret_files_never_enter_a_bundle(site):
    for rel in ("server.pem", "credentials.json", "assets/app.sqlite", "secrets.json", "id_rsa"):
        _write(site, rel, "KEY")
    assert not any(
        f.path in ("server.pem", "credentials.json", "assets/app.sqlite", "secrets.json", "id_rsa")
        for f in bundle_files(site, primary="index.html")
    )


def test_reference_paths_take_the_wider_media_list():
    from anton.core.artifacts.bundle import is_reference_path

    for ok in ("report.pdf", "media/clip.mp4", "a.webm", "a.mp3", "a.m4a", "a.wav", "a.ogg", "f.ttf", "f.otf",
               "map.geojson", "map.topojson", "rows.tsv", "logo.png"):
        assert is_reference_path(ok)
        assert is_bundle_path(ok) == ok.endswith(".png")
    for bad in ("backend.py", "app.exe", ".env", "metadata.json", "../x.pdf"):
        assert not is_reference_path(bad)


def test_dependency_folders_are_pruned_and_deep_ones_do_not_fail(site):
    """A deep node_modules, or a deep folder with no bundle file, never refuses the listing."""
    deep = site / "node_modules"
    for i in range(30):
        deep = deep / f"p{i}"
    _write(deep, "index.js", "x")
    _write(site, "venv/lib/x.js", "x")
    quiet = site / "notes"
    for i in range(20):
        quiet = quiet / f"d{i}"
    _write(quiet, "build.log", "x")
    paths = [f.path for f in bundle_files(site, primary="index.html")]
    assert not any(p.startswith(("node_modules/", "venv/", "notes/")) for p in paths)
    assert not is_bundle_path("node_modules/x.js") and not is_bundle_path("a/venv/x.js")


def test_a_bundle_file_past_the_depth_limit_still_refuses(site):
    deep = site
    for i in range(18):
        deep = deep / f"d{i}"
    _write(deep, "deep.png", b"x")
    with pytest.raises(BundleTooLarge):
        bundle_files(site, primary="index.html")


def test_the_walk_stops_past_the_folder_cap(site, monkeypatch):
    monkeypatch.setattr(bundle_mod, "MAX_DIRS", 5)
    for i in range(10):
        (site / "empty" / f"d{i}").mkdir(parents=True)
    with pytest.raises(BundleTooLarge):
        bundle_files(site, primary="index.html")


def test_redact_key_material():
    from anton.utils.datasources import redact_key_material

    body = "b3BlbnNzaC1rZXktdjEAAAAABG5vbmUAAAAEbm9uZQAAAAAAAAAB"
    pem = f"-----BEGIN OPENSSH PRIVATE KEY-----\n{body}\n-----END OPENSSH PRIVATE KEY-----"
    assert body not in redact_key_material(f"a\n{pem}\nb")
    assert body not in redact_key_material(f"-----BEGIN EC PRIVATE KEY-----\n{body}")  # cut off before END
    secret = "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY"
    ini = f"[default]\naws_access_key_id = AKIAIOSFODNN7EXAMPLE\naws_secret_access_key = {secret}\n"
    out = redact_key_material(ini)
    assert "AKIAIOSFODNN7EXAMPLE" not in out and "wJalrXUtn" not in out and "[default]" in out
    assert "wJ" not in redact_key_material(f'{{"aws_secret_access_key": "{secret}"}}')
    assert redact_key_material("plain text, a public cert is fine") == "plain text, a public cert is fine"


# ── third review of #964 ──────────────────────────────────────────────

_PEM_BODY = "MIIEowIBAAKCAQEAu1SU1LfVLPHCozMxH2Mo4lgOEePzNm0tRgeLezV6ffAt0gunVTLw7onLRnrq0"


@pytest.mark.parametrize(
    "text",
    [
        'var PEM="-----BEGIN RSA PRIVATE KEY-----";function parse(k){return k.indexOf(PEM)}\nwindow.app=1;',
        "const h='-----BEGIN PRIVATE KEY-----',f='-----END PRIVATE KEY-----';export{h,f};",
        "if(s.startsWith('-----BEGIN ENCRYPTED PRIVATE KEY-----'))throw new Error('x')\nvar rest=1;",
        'label.textContent="aws_secret_access_key: "+v; render();',
        '{"aws_secret_access_key_label":"Secret key","aws_secret_access_key":"<enter>","note":"ok"}',
        'a{background:url(data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk)}',
        "!function(e){var t={};function n(r){if(t[r])return t[r].exports}n.m=e}([]);var token=a.token||'';",
        '{"token": "abc", "tokens": [1, 2], "next_token": null, "bearer": "see docs"}',
    ],
)
def test_key_material_redaction_leaves_code_and_data_alone(text):
    """Third review 1-3: no truncation, no syntax breaks, no false hits."""
    from anton.utils.datasources import redact_key_material

    assert redact_key_material(text) == text


@pytest.mark.parametrize(
    "text",
    [
        f"-----BEGIN RSA PRIVATE KEY-----\n{_PEM_BODY}\n{_PEM_BODY[:40]}\n-----END RSA PRIVATE KEY-----",
        f'{{"private_key": "-----BEGIN PRIVATE KEY-----\\n{_PEM_BODY}\\n-----END PRIVATE KEY-----\\n"}}',
        f"-----BEGIN OPENSSH PRIVATE KEY-----\r\n{_PEM_BODY}\r\n",
        f"-----BEGIN EC PRIVATE KEY-----\n{_PEM_BODY}\n</script>",
        f"-----BEGIN RSA PRIVATE KEY-----\nProc-Type: 4,ENCRYPTED\nDEK-Info: AES-128-CBC,ABCDEF\n\n{_PEM_BODY}\n"
        "-----END RSA PRIVATE KEY-----",
    ],
)
def test_real_private_keys_are_redacted_and_nothing_after_them(text):
    from anton.utils.datasources import redact_key_material

    out = redact_key_material(text + "\nconst after = 1;")
    assert _PEM_BODY[:30] not in out and "[REDACTED_PRIVATE_KEY]" in out
    assert out.endswith("\nconst after = 1;")


def test_aws_secret_values_need_a_secret_shape():
    from anton.utils.datasources import redact_key_material

    secret = "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY"
    for text in (f"aws_secret_access_key = {secret}", f'"aws_secret_access_key": "{secret}"',
                 f"AWS_SECRET_ACCESS_KEY: {secret}"):
        assert secret not in redact_key_material(text)
    assert redact_key_material("aws_secret_access_key = short") == "aws_secret_access_key = short"


@pytest.mark.parametrize("token", [
    "ghp_" + "a" * 36, "github_pat_" + "A" * 22 + "_" + "b" * 59, "sk_live_" + "c" * 24, "rk_test_" + "d" * 24,
    "xoxb-1234567890-abcdefghij",
])
def test_provider_tokens_are_redacted(token):
    from anton.utils.datasources import redact_key_material

    assert token not in redact_key_material(f'{{"t": "{token}"}}')


def test_key_material_redaction_is_linear():
    import time

    from anton.utils.datasources import redact_key_material

    for text in ("-----BEGIN RSA PRIVATE KEY-----\n" + "A" * 4_000_000,
                 ("-----BEGIN " + "A" * 30 + " ") * 100_000,
                 " aws_secret_access_key" * 100_000,
                 ("ghp_" + "a" * 30 + " ") * 100_000):
        started = time.monotonic()
        redact_key_material(text)
        assert time.monotonic() - started < 2


@pytest.mark.parametrize("name", [
    "secret.json", "secrets.yaml", "secret-prod.env", "token.json", "tokens.txt", "my-tokens.json",
    "password.txt", "passwords.csv", "keys.json", "auth.json", "firebase-adminsdk-x1.json", "db.sqlite3.json",
    "backup.dump", "db.bak", "dump.sql",
])
def test_third_review_secret_names(name):
    from anton.core.artifacts.bundle import is_secret_name

    assert is_secret_name(name) and not is_bundle_path(name)


@pytest.mark.parametrize("name", [
    "secret-santa.html", "secrets.js", "tokenizer.js", "password-strength.js", "config.json", "keynote.css",
])
def test_code_and_pages_named_like_secrets_are_allowed(name):
    from anton.core.artifacts.bundle import is_secret_name

    assert not is_secret_name(name) and is_bundle_path(name)


def test_a_path_longer_than_the_cap_is_never_a_bundle_path():
    # cowork-server caps a version's record of its files at the same length.
    from anton.core.artifacts.bundle import MAX_PATH_CHARS, is_bundle_path

    ok = "a/" * ((MAX_PATH_CHARS - 6) // 2) + "x.png"
    assert len(ok) <= MAX_PATH_CHARS and is_bundle_path(ok)
    assert not is_bundle_path("a" * MAX_PATH_CHARS + ".png")
