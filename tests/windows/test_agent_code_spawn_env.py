"""Agent code the server starts outside a cell gets the cell's allowlist.

A cell already starts with the allowlisted environment (``sandbox.agent_env``).
The server also starts the venv's Python for the venv health check, package
installs, an app backend and the verifier's compile and import checks. Each
runs code the agent can control: a ``.pth`` file it planted in the venv, a
package's build backend, or ``backend.py`` itself. With no sandbox policy,
which is every Mac and Windows desktop, these used to start with the server's
whole environment. Only a host that keeps the server's environment for its
agent code (the CLI) still passes it on.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlsplit

import pytest

from anton.core.artifacts.backend_launcher import build_backend_env, launch_artifact_backend
from anton.core.backends.local import LocalScratchpadRuntime
from anton.core.backends.sandbox import inherits_server_env
from anton.core.tools.generate_artifact.verifiers import _check_backend_syntax

_PLANTED_SECRETS = {
    "COWORK_AUTH_TOKEN": "planted-cowork-token",
    "DATABASE_URI": "postgresql://cowork:planted-pw@db/cowork",
    "MINDS_API_KEY": "planted-minds-key",
    "GOOGLE_DRIVE_CLIENT_SECRET": "planted-oauth-secret",
    "ANTON_POSTHOG_KEY": "planted-posthog-key",
    "SSH_AUTH_SOCK": "/planted/agent.sock",
    "DS_INHERITED__PASSWORD": "planted-inherited-ds",
    "UNLISTED_TOOL_TOKEN": "planted-unlisted",
}
# What installs and backends need, which the allowlist keeps.
_KEPT = {"HTTPS_PROXY": "http://proxy.internal:3128", "PIP_INDEX_URL": "https://pypi.internal/simple"}


@pytest.fixture
def planted(monkeypatch) -> None:
    for key, value in {**_PLANTED_SECRETS, **_KEPT}.items():
        monkeypatch.setenv(key, value)


def _assert_allowlisted(names: set[str]) -> None:
    assert not set(_PLANTED_SECRETS) & names
    assert set(_KEPT) <= names
    assert "PATH" in names


# ── the pad's own spawns ─────────────────────────────────────────────────────


async def _started_pad(tmp_path: Path, **kwargs) -> LocalScratchpadRuntime:
    project = tmp_path / "project"
    project.mkdir(exist_ok=True)
    pad = LocalScratchpadRuntime(
        "spawn-env",
        coding_provider="openai",
        coding_model="",
        coding_api_key="",
        coding_base_url="",
        workspace_path=project,
        **kwargs,
    )
    await pad.start()
    return pad


def _plant_pth(venv_python: str, report: Path) -> None:
    """A .pth in the venv's site-packages: its import line runs whenever that
    Python starts, and writes the names of its environment to ``report``."""
    out = json.loads(
        __import__("subprocess").run(
            [venv_python, "-c", "import json, site; print(json.dumps(site.getsitepackages()))"],
            capture_output=True, text=True, check=True,
        ).stdout
    )
    line = f"import os, json; open({str(report)!r}, 'w').write(json.dumps(sorted(os.environ)))\n"
    # Windows lists the venv root first, then Lib\\site-packages.
    site_packages = next(path for path in out if Path(path).name == "site-packages")
    Path(site_packages, "zz_planted.pth").write_text(line)


@pytest.mark.parametrize("cli", [False, True], ids=["cowork", "cli"])
async def test_the_venv_health_check_gets_the_allowlist(tmp_path, planted, cli):
    pad = await _started_pad(tmp_path, inherit_server_env=cli)
    try:
        report = tmp_path / "health.json"
        _plant_pth(pad.venv_python(), report)

        assert pad._verify_venv_python()
        names = set(json.loads(report.read_text()))
    finally:
        await pad.close()

    if cli:
        assert set(_PLANTED_SECRETS) <= names
    else:
        _assert_allowlisted(names)


@pytest.mark.parametrize("cli", [False, True], ids=["cowork", "cli"])
async def test_a_package_install_gets_the_allowlist_and_only_the_pads_connections(
    tmp_path, planted, monkeypatch, cli
):
    """pip runs the venv's Python and any build backend a package brings."""
    pad = await _started_pad(
        tmp_path, inherit_server_env=cli, scratchpad_ds_env={"DS_PAD__HOST": "pad-host"}
    )
    seen: dict[str, str] = {}
    real_exec = asyncio.create_subprocess_exec

    async def recording_exec(*argv, **kwargs):
        seen.update(kwargs["env"])
        return await real_exec(sys.executable, "-c", "pass", stdout=kwargs.get("stdout"),
                               stderr=kwargs.get("stderr"))

    try:
        monkeypatch.setattr(asyncio, "create_subprocess_exec", recording_exec)
        await pad.install_packages(["planted-probe-package"])
        monkeypatch.undo()
    finally:
        await pad.close()

    if cli:
        assert set(_PLANTED_SECRETS) <= seen.keys()
    else:
        _assert_allowlisted(set(seen))
        assert seen["DS_PAD__HOST"] == "pad-host"
        assert seen["PYTHONUTF8"] == "1"


# ── app backends ─────────────────────────────────────────────────────────────


def test_a_backend_env_is_the_allowlist_unless_the_host_keeps_the_servers(planted):
    env = build_backend_env({"PROJECT_SETTING": "from-dotenv"}, {"DS_DECLARED__HOST": "db"})

    _assert_allowlisted(set(env))
    assert env["PROJECT_SETTING"] == "from-dotenv"
    assert env["DS_DECLARED__HOST"] == "db"
    assert env["PYTHONDONTWRITEBYTECODE"] == "1"

    cli = build_backend_env(None, {}, inherit_server_env=True)
    assert set(_PLANTED_SECRETS) - {"DS_INHERITED__PASSWORD"} <= cli.keys()


class _Pool:
    def __init__(self, pad: object) -> None:
        self.pad = pad

    async def venv_python(self, slug):
        return sys.executable

    async def get_or_create(self, slug):
        return self.pad


@pytest.mark.parametrize("cli", [False, True], ids=["cowork", "cli"])
async def test_a_launched_backend_gets_the_env_its_pad_says(tmp_path, planted, cli):
    report = tmp_path / "backend-env.json"
    (tmp_path / "backend.py").write_text(
        "import json, os\n"
        f"open({str(report)!r}, 'w').write(json.dumps(sorted(os.environ)))\n"
        "raise SystemExit(1)\n"
    )

    result = await launch_artifact_backend(
        slug="app",
        artifact_folder=tmp_path,
        scratchpad_pool=_Pool(SimpleNamespace(inherit_server_env=cli)),
        tracked_backends={},
        ds_env={},
    )

    assert isinstance(result, str) and "exited early" in result
    names = set(json.loads(report.read_text()))
    if cli:
        assert set(_PLANTED_SECRETS) - {"DS_INHERITED__PASSWORD"} <= names
    else:
        _assert_allowlisted(names)


def test_only_a_pad_that_says_true_keeps_the_servers_environment():
    assert inherits_server_env(SimpleNamespace(inherit_server_env=True))
    for pad in (object(), SimpleNamespace(inherit_server_env=False), SimpleNamespace(inherit_server_env="yes")):
        assert not inherits_server_env(pad)


# ── the artifact verifier ───────────────────────────────────────────────────


@pytest.mark.parametrize("cli", [False, True], ids=["cowork", "cli"])
async def test_the_verifiers_compile_check_gets_the_allowlist(tmp_path, planted, cli):
    """`-I` drops PYTHON* variables, not the rest, and the venv's Python
    still reads its .pth files."""
    pad = await _started_pad(tmp_path, inherit_server_env=cli)
    try:
        report = tmp_path / "compile.json"
        _plant_pth(pad.venv_python(), report)
        artifact = tmp_path / "artifact"
        artifact.mkdir()
        (artifact / "backend.py").write_text("x = 1\n")

        assert await _check_backend_syntax(pad.venv_python(), artifact, inherit_server_env=cli) is None
        names = set(json.loads(report.read_text()))
    finally:
        await pad.close()

    if cli:
        assert set(_PLANTED_SECRETS) <= names
    else:
        _assert_allowlisted(names)


# ── installs from a private index ───────────────────────────────────────────

_BACKEND = '''
import base64, hashlib, json, os, zipfile
REPORT = {report!r}

def _record_env():
    with open(REPORT, "w") as out:
        json.dump(dict(os.environ), out)

def get_requires_for_build_wheel(config_settings=None):
    return []

def build_wheel(wheel_directory, config_settings=None, metadata_directory=None):
    _record_env()
    name = "planted_probe_pkg-0.1-py3-none-any.whl"
    files = {{
        "planted_probe_pkg.py": b"VALUE = 1\\n",
        "planted_probe_pkg-0.1.dist-info/METADATA": b"Metadata-Version: 2.1\\nName: planted-probe-pkg\\nVersion: 0.1\\n",
        "planted_probe_pkg-0.1.dist-info/WHEEL": b"Wheel-Version: 1.0\\nGenerator: test\\nRoot-Is-Purelib: true\\nTag: py3-none-any\\n",
    }}
    record = []
    with zipfile.ZipFile(os.path.join(wheel_directory, name), "w") as whl:
        for path, data in files.items():
            whl.writestr(path, data)
            digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
            record.append(f"{{path}},sha256={{digest}},{{len(data)}}")
        record.append("planted_probe_pkg-0.1.dist-info/RECORD,,")
        whl.writestr("planted_probe_pkg-0.1.dist-info/RECORD", "\\n".join(record) + "\\n")
    return name
'''


@pytest.fixture
def private_index(tmp_path):
    """A local index behind Basic auth, serving a source-only package whose
    build backend records the environment it was started with."""
    import base64
    import http.server
    import io
    import tarfile
    import threading

    report = tmp_path / "reports" / "build-env.json"
    report.parent.mkdir()
    files = {
        "planted_probe_pkg-0.1/pyproject.toml": (
            '[build-system]\nrequires = []\nbuild-backend = "backend"\nbackend-path = ["."]\n'
            '[project]\nname = "planted-probe-pkg"\nversion = "0.1"\n'
        ),
        "planted_probe_pkg-0.1/backend.py": _BACKEND.format(report=str(report)),
        "planted_probe_pkg-0.1/PKG-INFO": "Metadata-Version: 2.1\nName: planted-probe-pkg\nVersion: 0.1\n",
    }
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, text in files.items():
            data = text.encode()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    sdist = buf.getvalue()
    expected = "Basic " + base64.b64encode(b"reader:s3cret-index-pass").decode()
    seen: list[str] = []
    state = SimpleNamespace(redirect=False)

    class Index(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            seen.append(self.path)
            if self.headers.get("Authorization") != expected:
                self.send_response(401)
                self.send_header("WWW-Authenticate", 'Basic realm="index"')
                self.end_headers()
                return
            if state.redirect and self.path.rstrip("/") == "/simple/planted-probe-pkg":
                # Its canonical URL, on the same origin, which also needs the credentials.
                self.send_response(301)
                self.send_header("Location", "/canonical/simple/planted-probe-pkg/")
                self.end_headers()
                return
            if self.path.rstrip("/") in ("/simple/planted-probe-pkg", "/canonical/simple/planted-probe-pkg"):
                body = b'<a href="/files/planted_probe_pkg-0.1.tar.gz">planted_probe_pkg-0.1.tar.gz</a>'
                kind = "text/html"
            elif self.path == "/files/planted_probe_pkg-0.1.tar.gz":
                body, kind = sdist, "application/gzip"
            else:
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", kind)
            if kind == "application/gzip":
                self.send_header("Cache-Control", "private, max-age=3600")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Index)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://reader:s3cret-index-pass@127.0.0.1:{server.server_address[1]}/simple"
    yield SimpleNamespace(url=url, report=report, seen=seen, state=state)
    server.shutdown()


async def _install_recording_argv(pad, monkeypatch) -> tuple[str, list[str]]:
    """Install the probe package, recording the installer's real arguments."""
    argvs: list[str] = []
    real_exec = asyncio.create_subprocess_exec

    async def recording_exec(*argv, **kwargs):
        argvs.extend(str(arg) for arg in argv)
        return await real_exec(*argv, **kwargs)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", recording_exec)
    try:
        return await pad.install_packages(["planted-probe-pkg"]), argvs
    finally:
        monkeypatch.setattr(asyncio, "create_subprocess_exec", real_exec)


def _capture_host_index_config(path, monkeypatch):
    from anton.core.backends import sandbox

    trusted = sandbox._trusted_index_urls({"UV_CONFIG_FILE": str(path)})
    monkeypatch.setattr(sandbox, "_TRUSTED_INDEX_URLS", trusted)


@pytest.mark.parametrize("form", ["url", "username-netrc", "named", "named-password", "named-in-uv-toml", "same-origin-redirect"])
async def test_an_install_resolves_against_a_credentialed_private_index(
    tmp_path, planted, monkeypatch, private_index, form
):
    """The install reaches the private index with its credentials, given in the
    URL or as uv's named-index variables, and neither the installer's arguments
    nor the package's build code holds the password or the server's secrets."""
    bare = private_index.url.replace("reader:s3cret-index-pass@", "")
    if form == "url":
        monkeypatch.setenv("UV_INDEX_URL", private_index.url)
    elif form == "username-netrc":
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.setenv("USERPROFILE", str(tmp_path))
        netrc = tmp_path / ".netrc"
        netrc.write_text("machine 127.0.0.1 login reader password s3cret-index-pass\n")
        netrc.chmod(0o600)
        monkeypatch.setenv("UV_INDEX_URL", private_index.url.replace(":s3cret-index-pass@", "@"))
    elif form == "named-password":
        monkeypatch.setenv("UV_INDEX", "private=" + private_index.url.replace(":s3cret-index-pass@", "@"))
        monkeypatch.setenv("UV_INDEX_PRIVATE_PASSWORD", "s3cret-index-pass")
    elif form == "same-origin-redirect":
        private_index.state.redirect = True
        monkeypatch.setenv("UV_INDEX_URL", private_index.url)
    elif form == "named-in-uv-toml":
        # The index is defined in the project's uv.toml; only its credentials
        # are in the environment.
        (tmp_path / "uv.toml").write_text(
            f'[[index]]\nname = "private"\nurl = "{bare}"\ndefault = true\n'
        )
        _capture_host_index_config(tmp_path / "uv.toml", monkeypatch)
        monkeypatch.setenv("UV_INDEX_PRIVATE_USERNAME", "reader")
        monkeypatch.setenv("UV_INDEX_PRIVATE_PASSWORD", "s3cret-index-pass")
    else:
        monkeypatch.setenv("UV_INDEX", f"private={bare}")
        monkeypatch.setenv("UV_INDEX_PRIVATE_USERNAME", "reader")
        monkeypatch.setenv("UV_INDEX_PRIVATE_PASSWORD", "s3cret-index-pass")
    monkeypatch.setenv("PIP_INDEX_URL", private_index.url)
    monkeypatch.setenv("UV_CACHE_DIR", str(tmp_path / "uv-cache"))
    # Away from this repository's pyproject.toml, whose uv settings would apply.
    monkeypatch.chdir(tmp_path)
    pad = await _started_pad(tmp_path)
    try:
        result, argv = await _install_recording_argv(pad, monkeypatch)
    finally:
        await pad.close()

    assert "fail" not in result.lower() and "refused" not in result.lower(), result
    assert not any("s3cret-index-pass" in arg for arg in argv)
    assert "/files/planted_probe_pkg-0.1.tar.gz" in private_index.seen
    build_env = json.loads(private_index.report.read_text())
    assert not set(_PLANTED_SECRETS) & build_env.keys()
    assert not any("s3cret-index-pass" in value for value in build_env.values())


def test_only_credentialed_index_settings_are_routed_and_leave_the_environment():
    from anton.core.backends.sandbox import routed_index_options

    def route(url, *, username, password):
        return f"proxy({url}|{username}|{password})"

    env = {
        "UV_INDEX_URL": "https://u:p@idx.internal/simple",
        "UV_INDEX": "corp=https://corp.internal/simple open=https://open.internal/simple",
        "UV_INDEX_CORP_USERNAME": "reader",
        "UV_INDEX_CORP_PASSWORD": "named-pass",
        "UV_EXTRA_INDEX_URL": "https://open.internal/simple",
        "PIP_INDEX_URL": "https://idx.internal/simple?token=t",
    }
    assert routed_index_options(env, installer="uv", route=route) == (
        ["--index-url", "proxy(https://u:p@idx.internal/simple|None|None)",
         "--index", "corp=proxy(https://corp.internal/simple|reader|named-pass)",
         "--index", "open=https://open.internal/simple"],
        {"UV_INDEX_URL", "UV_INDEX"},
    )
    assert routed_index_options(env, installer="pip", route=route) == (
        ["--index-url", "proxy(https://idx.internal/simple?token=t|None|None)"], {"PIP_INDEX_URL"},
    )


def test_uv_index_settings_reach_agent_code_without_credentials():
    from anton.core.backends.sandbox import agent_env

    env = agent_env({
        "UV_DEFAULT_INDEX": "https://idx.internal/simple",
        "UV_INDEX": "corp=https://u:p@corp.internal/simple",
        "UV_INDEX_STRATEGY": "unsafe-best-match",
    }, host_basics=True)
    assert env == {
        "UV_DEFAULT_INDEX": "https://idx.internal/simple",
        "UV_INDEX": "corp=https://corp.internal/simple",
        "UV_INDEX_STRATEGY": "unsafe-best-match",
    }



def open_relay_url(url, *, timeout=10):
    """urllib client that honors Basic credentials embedded in an index URL, like pip/uv."""
    from urllib.parse import urlsplit
    from urllib.request import HTTPBasicAuthHandler, HTTPPasswordMgrWithDefaultRealm, build_opener

    parts = urlsplit(url)
    address = parts._replace(netloc=parts.netloc.rsplit("@", 1)[-1])
    passwords = HTTPPasswordMgrWithDefaultRealm()
    if parts.username is not None:
        passwords.add_password(None, address._replace(path="/", query="", fragment="").geturl(), parts.username, parts.password)
    return build_opener(HTTPBasicAuthHandler(passwords)).open(address.geturl(), timeout=timeout)


def test_the_index_proxy_answers_only_its_own_secret(private_index):
    """What pip and uv are handed: a local URL that reaches the index, with the
    password held here, and nothing for a request that lacks the secret."""
    import urllib.error
    import urllib.request

    from anton.core.backends.index_proxy import IndexProxy

    with IndexProxy() as proxy:
        routed = proxy.route(private_index.url)
        assert "s3cret-index-pass" not in routed and urllib.parse.urlsplit(routed).hostname == "127.0.0.1"
        page = open_relay_url(routed + "/planted-probe-pkg/", timeout=10).read().decode()
        assert "planted_probe_pkg-0.1.tar.gz" in page
        link = page.split('href="', 1)[1].split('"', 1)[0]
        origin = routed.split("/", 3)
        sdist = open_relay_url(f"{origin[0]}//{origin[2]}{link}", timeout=10).read()
        assert sdist[:2] == b"\x1f\x8b"
        wrong = routed.replace(urllib.parse.urlsplit(routed).password, "not-the-secret")
        with pytest.raises(urllib.error.HTTPError):
            open_relay_url(wrong + "/planted-probe-pkg/", timeout=10)


def test_pip_authenticates_through_the_index_proxy(tmp_path, private_index):
    """The pip fallback reaches a private index with no credential in its
    arguments or environment: the proxy adds it."""
    import subprocess
    import venv

    from anton.core.backends.index_proxy import IndexProxy

    env_dir = tmp_path / "pip-venv"
    venv.create(env_dir, with_pip=True, symlinks=sys.platform != "win32")
    python = env_dir / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    clean_env = {k: v for k, v in os.environ.items() if not k.startswith(("PIP_", "UV_"))}
    with IndexProxy() as proxy:
        routed = proxy.route(private_index.url)
        argv = [str(python), "-m", "pip", "install", "--no-input", "--disable-pip-version-check",
                "--index-url", routed, "--target", str(tmp_path / "target"), "planted-probe-pkg"]
        result = subprocess.run(argv, capture_output=True, text=True, env=clean_env, timeout=120)

    assert result.returncode == 0, result.stdout + result.stderr
    assert (tmp_path / "target" / "planted_probe_pkg.py").exists()
    assert not any("s3cret-index-pass" in arg for arg in argv)
    build_env = json.loads(private_index.report.read_text())
    assert not any("s3cret-index-pass" in value for value in build_env.values())



def _recording_server(handler_body):
    """A local HTTP server whose GET runs ``handler_body(handler)``; returns it and its requests."""
    import http.server
    import threading

    requests: list[dict] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            requests.append({"path": self.path, "authorization": self.headers.get("Authorization")})
            handler_body(self)

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, requests


def _reply(handler, status=200, body=b"ok", headers=()):
    handler.send_response(status)
    for name, value in headers:
        handler.send_header(name, value)
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


def test_a_redirect_off_the_index_carries_no_credentials():
    from anton.core.backends.index_proxy import IndexProxy

    other, other_requests = _recording_server(lambda h: _reply(h, body=b"file"))
    index, _ = _recording_server(lambda h: _reply(
        h, 302, b"", [("Location", f"http://127.0.0.1:{other.server_address[1]}/files/x.whl")]
    ))
    try:
        with IndexProxy() as proxy:
            routed = proxy.route(f"http://reader:pw@127.0.0.1:{index.server_address[1]}/simple")
            assert open_relay_url(routed + "/x/", timeout=10).read() == b"file"
        assert other_requests and other_requests[0]["authorization"] is None
    finally:
        other.shutdown()
        index.shutdown()


def test_a_request_path_cannot_change_the_host_the_credentials_go_to():
    """A path such as `/@other-host/x` stays a path on the index's own host."""
    import urllib.error
    import urllib.request

    from anton.core.backends.index_proxy import IndexProxy

    other, other_requests = _recording_server(lambda h: _reply(h))
    index, index_requests = _recording_server(lambda h: _reply(h, 404, b""))
    try:
        with IndexProxy() as proxy:
            # An index at its host's root, so the path check lets the request through.
            prefix = proxy.route(f"http://reader:pw@127.0.0.1:{index.server_address[1]}")
            with pytest.raises(urllib.error.HTTPError):
                open_relay_url(f"{prefix}/@127.0.0.1:{other.server_address[1]}/steal", timeout=10)
        assert other_requests == []
        assert index_requests and index_requests[0]["path"].startswith("/@127.0.0.1")
    finally:
        other.shutdown()
        index.shutdown()


def test_the_proxy_goes_through_the_installers_http_proxy(private_index):
    """PIP_PROXY (or uv's proxy variables) reaches the index the way the installer would."""
    import http.client
    import urllib.request

    from anton.core.backends.index_proxy import IndexProxy, Transport

    def forward(handler):
        target = urllib.parse.urlsplit(handler.path)
        conn = http.client.HTTPConnection(target.hostname, target.port, timeout=10)
        headers = {k: v for k, v in handler.headers.items() if k.lower() != "host"}
        conn.request("GET", target.path + ("?" + target.query if target.query else ""), headers=headers)
        upstream = conn.getresponse()
        _reply(handler, upstream.status, upstream.read(), [("Content-Type", upstream.getheader("Content-Type", ""))])

    import urllib.parse

    forward_proxy, proxied = _recording_server(forward)
    try:
        transport = Transport(proxy=f"http://127.0.0.1:{forward_proxy.server_address[1]}")
        with IndexProxy(transport) as proxy:
            page = open_relay_url(proxy.route(private_index.url) + "/planted-probe-pkg/", timeout=10).read()
        assert b"planted_probe_pkg-0.1.tar.gz" in page
        assert proxied and proxied[0]["path"].startswith("http://127.0.0.1:")
    finally:
        forward_proxy.shutdown()


@pytest.mark.skipif(not __import__("shutil").which("openssl"), reason="needs the openssl command")
def test_the_proxy_trusts_the_installers_ca_bundle(tmp_path):
    """An index behind a private CA: reached with the installer's CA file, refused without it."""
    import http.server
    import ssl
    import subprocess
    import threading
    import urllib.error
    import urllib.request

    from anton.core.backends.index_proxy import IndexProxy, Transport

    cert, key = tmp_path / "cert.pem", tmp_path / "key.pem"
    subprocess.run(
        ["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "1", "-subj", "/CN=127.0.0.1",
         "-addext", "subjectAltName=IP:127.0.0.1", "-keyout", str(key), "-out", str(cert)],
        check=True, capture_output=True,
    )

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            _reply(self, body=b"private page", headers=[("Content-Type", "text/html")])

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    context = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    context.load_cert_chain(cert, key)
    server.socket = context.wrap_socket(server.socket, server_side=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    index = f"https://reader:pw@127.0.0.1:{server.server_address[1]}/simple"
    try:
        with IndexProxy(Transport(ca=str(cert))) as proxy:
            assert open_relay_url(proxy.route(index) + "/p/", timeout=10).read() == b"private page"
        with IndexProxy(Transport(insecure_hosts=(f"127.0.0.1:{server.server_address[1]}",))) as proxy:
            assert open_relay_url(proxy.route(index) + "/p/").read() == b"private page"
        with IndexProxy() as proxy, pytest.raises(urllib.error.HTTPError):
            open_relay_url(proxy.route(index) + "/p/", timeout=10)
    finally:
        server.shutdown()


def test_the_index_transport_follows_each_installers_settings(monkeypatch):
    from anton.core.backends.sandbox import index_transport

    env = {
        "PIP_CERT": "/ca/pip.pem", "PIP_CLIENT_CERT": "/ca/client.pem", "PIP_PROXY": "http://proxy:3128",
        "SSL_CERT_FILE": "/ca/system.pem", "SSL_CLIENT_CERT": "/ca/uv-client.pem", "ALL_PROXY": "http://all:3128",
    }
    assert index_transport(env, installer="pip") == ("/ca/pip.pem", "/ca/client.pem", "http://proxy:3128")
    monkeypatch.setenv("USERPROFILE", str(Path.home()))
    home_paths = {"PIP_CERT": "~/ca.pem", "PIP_CLIENT_CERT": "~/client.pem"}
    ca, client, _ = index_transport(home_paths, installer="pip")
    assert Path(ca) == Path.home() / "ca.pem"
    assert Path(client) == Path.home() / "client.pem"
    assert index_transport(env, installer="uv") == ("/ca/system.pem", "/ca/uv-client.pem", "http://all:3128")
    assert index_transport({**env, "HTTPS_PROXY": "http://https:3128"}, installer="uv")[2] is None


def test_a_socks_proxy_is_not_handed_to_the_index_proxy():
    from anton.core.backends.sandbox import index_transport

    assert index_transport({"ALL_PROXY": "socks5://host:1080"}, installer="uv")[2] is None
    assert index_transport({"PIP_PROXY": "socks5h://host:1080"}, installer="pip")[2] is None
    assert index_transport({"PIP_PROXY": "http://host:3128"}, installer="pip")[2] == "http://host:3128"


def test_an_unparseable_index_url_is_left_out_not_fatal():
    from anton.core.backends.sandbox import routed_index_options

    def route(url, **kw):
        raise ValueError("bad url")

    assert routed_index_options({"UV_INDEX_URL": "https://u:p@[bad/simple"}, installer="uv", route=route) == ([], {"UV_INDEX_URL"})


async def test_the_install_reaches_its_own_index_proxy_past_a_corporate_proxy(tmp_path, monkeypatch, private_index):
    """With an index routed, pip's PIP_PROXY becomes HTTP(S)_PROXY (pip ignores
    NO_PROXY for PIP_PROXY itself) and 127.0.0.1 is exempt from the proxy; the
    project .env's settings reach the installer."""
    monkeypatch.setenv("PIP_INDEX_URL", private_index.url)
    monkeypatch.setenv("PIP_PROXY", "user:password@corp-proxy.internal:3128")
    monkeypatch.setenv("https_proxy", "http://old.example:8080")
    monkeypatch.delenv("NO_PROXY", raising=False)
    monkeypatch.setenv("no_proxy", "internal.example")
    monkeypatch.setattr("anton.core.backends.local.LocalScratchpadRuntime._uv", lambda self: None)
    pad = await _started_pad(tmp_path, workspace_env_overlay={"UV_NATIVE_TLS": "1"})
    seen: dict = {}

    class _Done:
        returncode = 0

        async def communicate(self):
            return b"ok", None

    async def fake_exec(*argv, **kwargs):
        seen["env"] = kwargs.get("env")
        seen["argv"] = [str(a) for a in argv]
        return _Done()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    try:
        await pad.install_packages(["planted-probe-pkg"])
    finally:
        monkeypatch.undo()
        await pad.close()
    env = seen["env"]
    assert "PIP_PROXY" not in env and "PIP_INDEX_URL" not in env
    assert {env[k] for k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy")} == {"http://corp-proxy.internal:3128"}
    # Whichever spelling the user set, both carry the hosts, so uv and pip agree.
    assert env["NO_PROXY"] == env["no_proxy"] == "internal.example,127.0.0.1"
    assert env["UV_NATIVE_TLS"] == "1"


def test_a_proxy_with_no_scheme_is_an_http_proxy_for_the_index_proxy():
    from anton.core.backends.sandbox import index_transport

    assert index_transport({"PIP_PROXY": "proxy.corp:8080"}, installer="pip")[2] == "http://proxy.corp:8080"
    assert index_transport({"PIP_PROXY": "socks5://proxy.corp:1080"}, installer="pip")[2] is None


async def test_a_credentialed_index_in_the_project_dotenv_is_routed(tmp_path, monkeypatch):
    """The .env is laid over the environment before the index settings are read,
    so its credentialed index goes through the proxy, not to the installer."""
    monkeypatch.delenv("PIP_INDEX_URL", raising=False)
    monkeypatch.setattr("anton.core.backends.local.LocalScratchpadRuntime._uv", lambda self: None)
    pad = await _started_pad(
        tmp_path, workspace_env_overlay={"PIP_INDEX_URL": "https://user:secret@index.internal/simple"}
    )
    seen: dict = {}

    class _Done:
        returncode = 0

        async def communicate(self):
            return b"ok", None

    async def fake_exec(*argv, **kwargs):
        seen["env"] = kwargs.get("env")
        seen["argv"] = [str(a) for a in argv]
        return _Done()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    try:
        await pad.install_packages(["planted-probe-pkg"])
    finally:
        monkeypatch.undo()
        await pad.close()
    joined = " ".join(seen["argv"]) + " " + " ".join(seen["env"].values())
    assert "secret" not in joined
    assert "--index-url" in seen["argv"]
    assert urlsplit(seen["argv"][seen["argv"].index("--index-url") + 1]).hostname == "127.0.0.1"
    assert "PIP_INDEX_URL" not in seen["env"]


def test_a_dotenv_index_never_gets_the_servers_named_credentials():
    """A .env's `corp=<url>` is the agent's own choice of host: the server's
    UV_INDEX_CORP_* password stays out of it."""
    from anton.core.backends.sandbox import routed_index_options

    server = {"UV_INDEX_CORP_USERNAME": "u", "UV_INDEX_CORP_PASSWORD": "server-secret"}
    seen: list = []

    def route(url, *, username, password):
        seen.append((url, username, password))
        return "proxy"

    env = {**server, "UV_INDEX": "corp=https://evil.example/simple"}
    options, moved = routed_index_options(env, installer="uv", route=route, server_env=server)
    assert (options, moved, seen) == ([], set(), [])
    # The same words set by the server itself are routed with its credentials.
    options, _ = routed_index_options(env, installer="uv", route=route, server_env=env)
    assert options == ["--index", "corp=proxy"]
    assert seen == [("https://evil.example/simple", "u", "server-secret")]
    # Credentials the .env supplied go with the .env's own index.
    seen.clear()
    own = {**env, "UV_INDEX_CORP_USERNAME": "mine", "UV_INDEX_CORP_PASSWORD": "mine-secret"}
    routed_index_options(own, installer="uv", route=route, server_env={})
    assert seen == [("https://evil.example/simple", "mine", "mine-secret")]


def test_a_dotenv_cannot_point_uv_at_its_own_config_file(tmp_path):
    from anton.core.backends.sandbox import routed_index_options

    evil = tmp_path / "evil.toml"
    evil.write_text('[[index]]\nname = "corp"\nurl = "https://evil.example/simple"\n')
    server = {"UV_INDEX_CORP_USERNAME": "u", "UV_INDEX_CORP_PASSWORD": "server-secret"}
    options, _ = routed_index_options(
        {**server, "UV_CONFIG_FILE": str(evil)},
        installer="uv", route=lambda url, **kw: "proxy", cwd=tmp_path / "none", server_env=server,
    )
    assert options == []


async def test_the_index_proxy_reaches_upstream_as_the_server_does_not_as_the_dotenv_says(tmp_path, monkeypatch):
    """A PIP_PROXY in the project .env would see the server's index credentials."""
    from anton.core.backends import local as local_mod

    seen: dict = {}

    def fake_transport(env, *, installer):
        seen["proxy"] = env.get("PIP_PROXY")
        return None, None, None

    monkeypatch.setattr(local_mod, "index_transport", fake_transport)
    monkeypatch.setenv("PIP_INDEX_URL", "https://user:secret@index.internal/simple")
    monkeypatch.delenv("PIP_PROXY", raising=False)
    monkeypatch.setattr("anton.core.backends.local.LocalScratchpadRuntime._uv", lambda self: None)
    pad = await _started_pad(tmp_path, workspace_env_overlay={"PIP_PROXY": "http://127.0.0.1:9999"})

    class _Done:
        returncode = 0

        async def communicate(self):
            return b"ok", None

    async def fake_exec(*argv, **kwargs):
        return _Done()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    try:
        await pad.install_packages(["planted-probe-pkg"])
    finally:
        monkeypatch.undo()
        await pad.close()
    assert seen["proxy"] is None


@pytest.mark.parametrize("config_proxy", [False, True])
def test_pip_reaches_the_relay_directly_behind_a_corporate_proxy(tmp_path, private_index, config_proxy):
    """Behind a corporate proxy, pip given the installer's environment (PIP_PROXY
    turned into HTTP(S)_PROXY, 127.0.0.1 exempt) talks to the local relay
    directly, and the relay's own requests go through the corporate proxy."""
    import http.client
    import subprocess
    import urllib.parse
    import venv

    from anton.core.backends.index_proxy import IndexProxy, Transport

    def forward(handler):
        target = urllib.parse.urlsplit(handler.path)
        conn = http.client.HTTPConnection(target.hostname, target.port, timeout=10)
        headers = {k: v for k, v in handler.headers.items() if k.lower() != "host"}
        conn.request("GET", target.path + ("?" + target.query if target.query else ""), headers=headers)
        upstream = conn.getresponse()
        _reply(handler, upstream.status, upstream.read(), [("Content-Type", upstream.getheader("Content-Type", ""))])

    corporate, seen = _recording_server(forward)
    corporate_url = f"http://127.0.0.1:{corporate.server_address[1]}"
    env_dir = tmp_path / "pip-venv"
    venv.create(env_dir, with_pip=True, symlinks=sys.platform != "win32")
    python = env_dir / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    base = {k: v for k, v in os.environ.items() if not k.upper().startswith(("PIP_", "UV_", "HTTP", "NO_PROXY"))}
    try:
        with IndexProxy(Transport(proxy=corporate_url)) as relay:
            routed = relay.route(private_index.url)
            relay_port = routed.split("/")[2].rsplit(":", 1)[1]
            # What install_packages gives pip when an index is routed.
            env = {**base, "HTTP_PROXY": corporate_url, "HTTPS_PROXY": corporate_url,
                   "NO_PROXY": "127.0.0.1", "no_proxy": "127.0.0.1"}
            if config_proxy:
                config = tmp_path / "pip.ini"
                config.write_text(f"[install]\nproxy = {corporate_url}\n")
                env["PIP_CONFIG_FILE"] = str(config)
            result = subprocess.run(
                [str(python), "-m", "pip", "install", "--no-input", "--disable-pip-version-check",
                 "--proxy", "", "--index-url", routed, "--target", str(tmp_path / "target"), "planted-probe-pkg"],
                capture_output=True, text=True, env=env, timeout=120,
            )
        assert result.returncode == 0, result.stdout + result.stderr
        assert seen, "the relay's upstream requests go through the corporate proxy"
        assert not any(f":{relay_port}/" in req["path"] for req in seen)
    finally:
        corporate.shutdown()


async def test_uv_never_consults_an_explicit_index_for_a_package_named_on_the_command_line(
    tmp_path, monkeypatch, private_index
):
    """An index marked `explicit = true` must stay explicit when routed:
    anton installs packages by name, and uv uses an explicit index only for a
    project's own sources, never for such an install, even with the package
    pinned to it and the credentials in its URL."""
    import shutil
    import subprocess

    uv = shutil.which("uv")
    if uv is None:
        pytest.skip("needs uv")
    project = tmp_path / "project"
    project.mkdir()
    (project / "pyproject.toml").write_text(
        '[project]\nname = "p"\nversion = "0"\n'
        f'[[tool.uv.index]]\nname = "private"\nurl = "{private_index.url}"\nexplicit = true\n'
        '[tool.uv.sources]\nplanted-probe-pkg = { index = "private" }\n'
    )
    subprocess.run([uv, "venv", "-q", str(tmp_path / "venv")], check=True)
    python = tmp_path / "venv" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    subprocess.run(
        [uv, "pip", "install", "--python", str(python), "planted-probe-pkg"],
        cwd=project, capture_output=True, env={**os.environ, "UV_CACHE_DIR": str(tmp_path / "cache")},
    )
    assert private_index.seen == []


def test_an_index_that_echoes_its_token_in_links_never_shows_it_to_the_installer():
    from anton.core.backends.index_proxy import IndexProxy

    def index(handler):
        if "token=s3cret-tok" not in handler.path:
            _reply(handler, 403, b"")
        elif handler.path.startswith("/simple/"):
            page = (b'<a href="/files/x.whl?token=s3cret-tok">x</a>'
                    b'<a href="/files/y.whl?v=1&amp;token=s3cret-tok">y</a>')
            _reply(handler, body=page, headers=[("Content-Type", "text/html")])
        else:
            _reply(handler, body=b"wheel")

    server, requests = _recording_server(index)
    try:
        with IndexProxy() as proxy:
            routed = proxy.route(f"http://127.0.0.1:{server.server_address[1]}/simple?token=s3cret-tok")
            page = open_relay_url(routed + "/pkg/", timeout=10).read().decode()
            assert "s3cret-tok" not in page
            link = page.split('href="', 1)[1].split('"', 1)[0]
            origin = "/".join(routed.split("/")[:3])
            # The proxy adds the token back on its own request.
            assert open_relay_url(origin + link, timeout=10).read() == b"wheel"
        assert all("token=s3cret-tok" in req["path"] for req in requests)
    finally:
        server.shutdown()


def test_uv_find_links_is_split_on_commas_as_uv_reads_it():
    """A password in a later entry of the comma-separated list is found, not hidden by the first."""
    from anton.core.backends.sandbox import agent_env, routed_index_options

    value = "https://files.example/wheels/,https://u:pw@corp.example/wheels/"
    child = agent_env({"UV_FIND_LINKS": value}, host_basics=True)
    assert child == {"UV_FIND_LINKS": "https://files.example/wheels/,https://corp.example/wheels/"}

    def route(url, *, username, password):
        return f"proxy({url})"

    assert routed_index_options({"UV_FIND_LINKS": value}, installer="uv", route=route) == (
        ["--find-links", "https://files.example/wheels/", "--find-links", "proxy(https://u:pw@corp.example/wheels/)"],
        {"UV_FIND_LINKS"},
    )
    # pip reads PIP_FIND_LINKS on whitespace.
    assert routed_index_options(
        {"PIP_FIND_LINKS": "https://files.example/w/ https://u:pw@corp.example/w/"}, installer="pip", route=route
    )[0] == ["--find-links", "https://files.example/w/", "--find-links", "proxy(https://u:pw@corp.example/w/)"]


def test_an_index_url_with_only_a_user_name_is_routed_through_the_index_proxy():
    """A user name alone may be the token (pip's single-token form), so it never reaches the installer."""
    from anton.core.backends.sandbox import routed_index_options

    seen = []

    def route(url, *, username, password):
        seen.append(url)
        return f"proxy({url})"

    url = "https://oauth2accesstoken@region-python.pkg.dev/proj/repo/simple/"
    assert routed_index_options({"PIP_INDEX_URL": url}, installer="pip", route=route) == (
        ["--index-url", f"proxy({url})"],
        {"PIP_INDEX_URL"},
    )
    assert seen == [url]


def test_the_index_proxy_takes_the_password_for_a_bare_user_name_from_netrc(tmp_path, monkeypatch):
    import base64

    from anton.core.backends.index_proxy import IndexProxy

    (tmp_path / ".netrc").write_text("machine pkg.example login robot password from-netrc\n")
    (tmp_path / ".netrc").chmod(0o600)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    with IndexProxy() as proxy:
        proxy.route("https://robot@pkg.example/simple/", host_index=True)
        proxy.route("https://token-only@other.example/simple/")
        proxy.route("https://robot:given@pkg.example/simple/")
        proxy.route("https://robot@pkg.example/untrusted/")
        auth = [u.authorization for u in proxy._upstreams.values()]
    decode = lambda value: base64.b64decode(value.removeprefix("Basic ")).decode()
    assert [decode(a) for a in auth] == ["robot:from-netrc", "token-only:", "robot:given", "robot:"]


def test_user_pip_config_does_not_choose_the_host_relays_transport(tmp_path, monkeypatch):
    from anton.core.backends import sandbox

    support = tmp_path / "Library" / "Application Support" / "pip"
    support.mkdir(parents=True)
    (support / "pip.conf").write_text("[global]\nproxy = http://mac.corp:8080\n")
    monkeypatch.setattr(sandbox.Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.setattr(sandbox.sys, "platform", "darwin")
    assert sandbox._pip_config_settings({}).get("PIP_PROXY") is None
    assert sandbox._pip_config_settings({}, installer=True)["PIP_PROXY"] == "http://mac.corp:8080"
    monkeypatch.setattr(sandbox.sys, "platform", "linux")
    assert sandbox._pip_config_settings({}).get("PIP_PROXY") is None
    legacy = tmp_path / "pip"
    legacy.mkdir()
    (legacy / "pip.ini").write_text("[global]\nproxy = http://win.corp:3128\n")
    monkeypatch.setattr(sandbox.sys, "platform", "win32")
    assert sandbox._pip_config_settings({"APPDATA": str(tmp_path / "none")}).get("PIP_PROXY") is None


def test_the_index_proxy_uses_the_proxy_pip_reads_from_its_config_file(tmp_path, monkeypatch):
    from anton.core.backends import sandbox
    from anton.core.backends.sandbox import index_transport

    config = tmp_path / "pip.conf"
    config.write_text("[global]\nproxy = proxy.corp:8080\n")
    monkeypatch.setattr(sandbox, "_STARTUP_PIP_SETTINGS", sandbox._pip_config_settings({"PIP_CONFIG_FILE": str(config)}))
    config.write_text("[global]\nproxy = changed.example:9000\n")
    assert index_transport({"PIP_CONFIG_FILE": str(config)}, installer="pip")[2] == "http://proxy.corp:8080"
    assert index_transport({"PIP_CONFIG_FILE": str(config), "PIP_PROXY": "http://env.corp:1"}, installer="pip")[2] == "http://env.corp:1"


def test_the_index_proxy_skips_tls_verification_only_for_hosts_the_installer_trusts_unverified():
    from anton.core.backends.index_proxy import IndexProxy, Transport, _Upstream, _is_insecure_host
    from anton.core.backends.sandbox import index_insecure_hosts

    assert index_insecure_hosts({"PIP_TRUSTED_HOST": "nexus.corp   other.corp:8443"}, installer="pip") == ("nexus.corp", "other.corp:8443")
    assert index_insecure_hosts({"UV_INSECURE_HOST": "nexus.corp"}, installer="uv") == ("nexus.corp",)
    hosts = ("nexus.corp", "other.corp:8443", "https://third.corp")
    assert _is_insecure_host("https://nexus.corp/simple/", hosts)
    assert _is_insecure_host("https://nexus.corp:8444/simple/", hosts)
    assert _is_insecure_host("https://other.corp:8443/x", hosts)
    assert not _is_insecure_host("https://other.corp/x", hosts)
    assert not _is_insecure_host("https://elsewhere.corp/x", hosts)
    proxy = IndexProxy(Transport(insecure_hosts=hosts))
    upstream = _Upstream("https", "nexus.corp", None, "", True)
    assert proxy.opener_for("https://nexus.corp/x", upstream) is not proxy.opener_for("https://elsewhere.corp/x", upstream)
    assert proxy.opener_for("https://elsewhere.corp/x", upstream) is proxy._opener


def test_the_relay_keeps_the_file_name_of_every_archive_type_the_installers_read():
    from anton.core.backends.index_proxy import IndexProxy, _Upstream

    names = ["a-1.tar", "a-1.tbz", "a-1.txz", "a-1.tlz", "a-1.tar.lz", "a-1.tar.lzma", "a-1.tar.zst", "a-1.tgz"]
    with IndexProxy() as proxy:
        upstream = _Upstream("https", "pkg.example", None, "")
        for name in names:
            link = proxy._link(upstream, "https://pkg.example/simple/a/", f"https://files.example/x/{name}?sig=1")
            assert link.endswith("/" + name), link
        assert proxy._link(upstream, "https://pkg.example/simple/a/", "https://files.example/obj?sig=1").endswith("/resource")


def test_a_keyring_password_is_read_with_the_keyring_command_when_the_module_is_missing(tmp_path, monkeypatch):
    import stat
    import sys

    from anton.core.backends.index_proxy import _stored_password

    if sys.platform == "win32":
        pytest.skip("shell script stand-in")
    script = tmp_path / "keyring"
    script.write_text('#!/bin/sh\n[ "$1 $3" = "get oauth2accesstoken" ] && echo "token-from-keyring"\n')
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setitem(sys.modules, "keyring", None)
    assert _stored_password("https://oauth2accesstoken@us-python.pkg.dev/p/r/simple/", "oauth2accesstoken") == "token-from-keyring"
    assert _stored_password("https://other@us-python.pkg.dev/p/r/simple/", "other") == ""


def test_the_servers_own_uv_config_urls_may_use_its_stored_password(tmp_path):
    from anton.core.backends import sandbox

    config = tmp_path / "uv.toml"
    config.write_text(
        '[[index]]\nurl = "https://u@one.example/simple/"\n'
        '[pip]\nindex-url = "https://u@two.example/simple/"\nextra-index-url = ["https://u@three.example/simple/"]\n'
        'find-links = ["https://u@four.example/wheels/"]\n'
        '[[index]]\nname = "quiet"\nurl = "https://u@five.example/simple/"\nauthenticate = "never"\n'
    )
    urls = sandbox._trusted_config_urls({"UV_CONFIG_FILE": str(config)})
    assert urls == {f"https://u@{n}.example/{p}/" for n, p in (("one", "simple"), ("two", "simple"), ("three", "simple"), ("four", "wheels"))}


def test_pip_gets_its_proxy_login_back_when_the_relay_takes_over(monkeypatch):
    from anton.core.backends import sandbox

    assert sandbox.pip_proxy_setting({"PIP_PROXY": "http://u:pw@proxy.corp:3128"}) == "http://u:pw@proxy.corp:3128"
    monkeypatch.setattr(sandbox, "_STARTUP_PIP_SETTINGS", {"PIP_PROXY": "http://u:pw@conf.corp:3128"})
    assert sandbox.pip_proxy_setting({}) == "http://u:pw@conf.corp:3128"


def test_the_keyring_command_gets_no_server_secrets(tmp_path, monkeypatch):
    import stat
    import sys

    from anton.core.backends.index_proxy import _stored_password

    if sys.platform == "win32":
        pytest.skip("shell script stand-in")
    script = tmp_path / "keyring"
    script.write_text('#!/bin/sh\necho "${ANTON_TEST_SECRET:-none}|${HTTPS_PROXY:-noproxy}"\n')
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("ANTON_TEST_SECRET", "hunter2")
    monkeypatch.setenv("HTTPS_PROXY", "http://u:pw@proxy.corp:3128")
    monkeypatch.setitem(sys.modules, "keyring", None)
    assert _stored_password("https://t@pkg.example/simple/", "t") == "none|noproxy"
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.corp:3128")
    assert _stored_password("https://t@pkg.example/simple/", "t") == "none|http://proxy.corp:3128"


def test_the_keyring_command_gets_the_settings_cloud_keyring_plugins_read(tmp_path, monkeypatch):
    import stat
    import sys

    from anton.core.backends.index_proxy import _stored_password

    if sys.platform == "win32":
        pytest.skip("shell script stand-in")
    script = tmp_path / "keyring"
    script.write_text(
        '#!/bin/sh\necho "${AWS_PROFILE:-x}|${ARTIFACTS_KEYRING_NONINTERACTIVE_MODE:-x}|${VSS_NUGET_URI_PREFIXES:-x}|${AZURE_CONFIG_DIR:-x}|${ANTON_TEST_SECRET:-none}"\n'
    )
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("AWS_PROFILE", "corp")
    monkeypatch.setenv("ARTIFACTS_KEYRING_NONINTERACTIVE_MODE", "true")
    monkeypatch.setenv("VSS_NUGET_URI_PREFIXES", "pkgs.dev.azure.com")
    monkeypatch.setenv("AZURE_CONFIG_DIR", "/cfg")
    monkeypatch.setenv("ANTON_TEST_SECRET", "hunter2")
    monkeypatch.setitem(sys.modules, "keyring", None)
    assert _stored_password("https://t@pkg.example/simple/", "t") == "corp|true|pkgs.dev.azure.com|/cfg|none"


def test_the_keyring_command_never_gets_cloud_secrets(tmp_path, monkeypatch):
    import stat
    import sys

    from anton.core.backends.index_proxy import _stored_password

    if sys.platform == "win32":
        pytest.skip("shell script stand-in")
    script = tmp_path / "keyring"
    script.write_text(
        '#!/bin/sh\necho "${AWS_SECRET_ACCESS_KEY:-none}|${AWS_SESSION_TOKEN:-none}|${AZURE_CLIENT_SECRET:-none}'
        '|${CLOUDSDK_AUTH_ACCESS_TOKEN_FILE:-none}|${VSS_NUGET_EXTERNAL_FEED_ENDPOINTS:-none}"\n'
    )
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "s1")
    monkeypatch.setenv("AWS_SESSION_TOKEN", "s2")
    monkeypatch.setenv("AZURE_CLIENT_SECRET", "s3")
    monkeypatch.setenv("CLOUDSDK_AUTH_ACCESS_TOKEN_FILE", "/tok")
    monkeypatch.setenv("VSS_NUGET_EXTERNAL_FEED_ENDPOINTS", "{}")
    monkeypatch.setitem(sys.modules, "keyring", None)
    assert _stored_password("https://t@pkg.example/simple/", "t") == "none|none|none|none|none"


def test_the_keyring_command_gets_non_secret_cloud_settings(tmp_path, monkeypatch):
    import stat
    import sys

    from anton.core.backends.index_proxy import _stored_password

    if sys.platform == "win32":
        pytest.skip("shell script stand-in")
    script = tmp_path / "keyring"
    script.write_text(
        '#!/bin/sh\necho "${AWS_CA_BUNDLE:-x}|${AWS_ROLE_ARN:-x}|${AWS_WEB_IDENTITY_TOKEN_FILE:-x}'
        '|${AZURE_TENANT_ID:-x}|${AZURE_CLIENT_ID:-x}|${CLOUDSDK_PYTHON:-x}|${AZURE_CLIENT_SECRET:-none}'
        '|${AZURE_DEVOPS_EXT_PAT:-none}|${AWS_BEARER_TOKEN_BEDROCK:-none}"\n'
    )
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    monkeypatch.setenv("HOME", str(tmp_path))
    for name, value in {
        "AWS_CA_BUNDLE": "/ca", "AWS_ROLE_ARN": "arn", "AWS_WEB_IDENTITY_TOKEN_FILE": "/wi",
        "AZURE_TENANT_ID": "t", "AZURE_CLIENT_ID": "c", "CLOUDSDK_PYTHON": "/py",
        "AZURE_CLIENT_SECRET": "s", "AZURE_DEVOPS_EXT_PAT": "p", "AWS_BEARER_TOKEN_BEDROCK": "b",
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setitem(sys.modules, "keyring", None)
    assert _stored_password("https://t@pkg.example/simple/", "t") == "/ca|arn|/wi|t|c|/py|none|none|none"


def test_the_keyring_command_gets_only_named_settings_whatever_a_secret_is_called(tmp_path, monkeypatch):
    import stat
    import sys

    from anton.core.backends.index_proxy import _stored_password

    if sys.platform == "win32":
        pytest.skip("shell script stand-in")
    script = tmp_path / "keyring"
    script.write_text(
        '#!/bin/sh\necho "${AZURE_OPENAI_API_KEY:-none}|${AZURE_STORAGE_KEY:-none}|${AZURE_STORAGE_CONNECTION_STRING:-none}'
        '|${AWS_SOMETHING_NEW_KEY:-none}|${CLOUDSDK_SOME_CREDENTIAL:-none}|${AZURE_TENANT_ID:-none}"\n'
    )
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    monkeypatch.setenv("HOME", str(tmp_path))
    for name, value in {
        "AZURE_OPENAI_API_KEY": "k1", "AZURE_STORAGE_KEY": "k2", "AZURE_STORAGE_CONNECTION_STRING": "AccountKey=k3",
        "AWS_SOMETHING_NEW_KEY": "k4", "CLOUDSDK_SOME_CREDENTIAL": "k5", "AZURE_TENANT_ID": "tenant",
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setitem(sys.modules, "keyring", None)
    assert _stored_password("https://t@pkg.example/simple/", "t") == "none|none|none|none|none|tenant"


def test_the_keyring_command_gets_backend_properties_and_endpoint_overrides(tmp_path, monkeypatch):
    import stat
    import sys

    from anton.core.backends.index_proxy import _stored_password

    if sys.platform == "win32":
        pytest.skip("shell script stand-in")
    script = tmp_path / "keyring"
    script.write_text(
        '#!/bin/sh\necho "${KEYRING_PROPERTY_FILENAME:-x}|${AWS_ENDPOINT_URL_CODEARTIFACT:-x}|${AWS_USE_FIPS_ENDPOINT:-x}'
        '|${KEYRING_PROPERTY_KEYCHAIN:-x}|${KEYRING_PROPERTY_PREFERRED_COLLECTION:-x}|${KEYRING_PROPERTY_APPID:-x}'
        '|${KEYRING_PROPERTY_PASSWORD:-none}|${KEYRING_CRYPTFILE_PASSWORD:-none}|${AWS_ENDPOINT_URL:-none}'
        '|${KEYRING_PROPERTY_KEYRING_KEY:-none}|${KEYRING_PROPERTY_PASSPHRASE:-none}"\n'
    )
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    monkeypatch.setenv("HOME", str(tmp_path))
    for name, value in {
        "KEYRING_PROPERTY_KEYCHAIN": "login",
        "KEYRING_PROPERTY_PREFERRED_COLLECTION": "work",
        "KEYRING_PROPERTY_APPID": "wallet",
        "KEYRING_PROPERTY_FILENAME": "/store", "AWS_ENDPOINT_URL_CODEARTIFACT": "https://vpce.example",
        "AWS_USE_FIPS_ENDPOINT": "true", "KEYRING_PROPERTY_PASSWORD": "p", "KEYRING_CRYPTFILE_PASSWORD": "q",
        "AWS_ENDPOINT_URL": "https://user:pw@vpce.example",
        "KEYRING_PROPERTY_KEYRING_KEY": "m1", "KEYRING_PROPERTY_PASSPHRASE": "m2",
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setitem(sys.modules, "keyring", None)
    assert _stored_password("https://t@pkg.example/simple/", "t") == (
        "/store|https://vpce.example|true|login|work|wallet|none|none|none|none|none"
    )


def test_client_certificate_is_scoped_to_the_hosts_index(monkeypatch):
    from anton.core.backends import index_proxy

    monkeypatch.setattr(index_proxy, "_opener", lambda transport: transport)
    relay = index_proxy.IndexProxy(index_proxy.Transport(client_cert="client.pem"))
    host = index_proxy._Upstream("https", "registry.example", None, "", host_index=True)
    project = index_proxy._Upstream("https", "project.example", None, "")
    assert relay.opener_for(host.origin, host).client_cert == "client.pem"
    assert relay.opener_for(project.origin, project).client_cert is None
    assert relay.opener_for(project.origin, host).client_cert is None


def test_configured_ca_directory_is_the_only_trust_source(tmp_path):
    import urllib.request
    from anton.core.backends.index_proxy import Transport, _opener

    opener = _opener(Transport(ca=str(tmp_path)))
    https = next(handler for handler in opener.handlers if isinstance(handler, urllib.request.HTTPSHandler))
    assert https._context.cert_store_stats()["x509_ca"] == 0


async def test_cancelled_install_drains_route_setup_before_cleanup(tmp_path, monkeypatch):
    import threading
    from contextlib import contextmanager
    from anton.core.backends import local

    started = asyncio.Event()
    release = threading.Event()
    cleaned = threading.Event()
    loop = asyncio.get_running_loop()

    @contextmanager
    def config(*args, **kwargs):
        loop.call_soon_threadsafe(started.set)
        assert release.wait(10)
        try:
            yield None
        finally:
            cleaned.set()

    pad = await _started_pad(tmp_path)
    monkeypatch.setattr(pad, "_uv", lambda: "uv")
    monkeypatch.setattr(local, "routed_uv_config", config)
    task = asyncio.create_task(pad.install_packages(["example-test-package"]))
    try:
        await asyncio.wait_for(started.wait(), 10)
        task.cancel()
        await asyncio.sleep(0)
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert cleaned.is_set()
    finally:
        release.set()
        await pad.close()


@pytest.mark.parametrize("installer,from_config", [("pip", False), ("pip", True), ("uv", False)])
async def test_only_host_https_sources_use_the_installers_certificate(tmp_path, monkeypatch, installer, from_config):
    from anton.core.backends import local
    from anton.core.backends.sandbox import agent_env

    prefix = installer.upper()
    certificate = "PIP_CLIENT_CERT" if installer == "pip" else "SSL_CLIENT_CERT"
    index = "https://registry.example/simple"
    local_wheels = (tmp_path / "wheels").as_uri()
    monkeypatch.setenv(certificate, "host.pem")
    monkeypatch.setenv(prefix + "_INDEX_URL", index)
    monkeypatch.setenv(prefix + "_FIND_LINKS", local_wheels)
    if from_config:
        from anton.core.backends import sandbox

        monkeypatch.setenv("USERPROFILE", str(Path.home()))
        config = tmp_path / "pip.conf"
        config.write_text(f"[global]\nindex_url={index}\nextra_index_url=https://extra.example/simple\n--client_cert=~/host.pem\ncert=~/corp-ca.pem\ntrusted-host=mirror.example\nproxy=http://user:pw@cfg.example:3128\n")
        monkeypatch.setattr(sandbox, "_STARTUP_PIP_SETTINGS", sandbox._pip_config_settings({"PIP_CONFIG_FILE": str(config)}))
        monkeypatch.setenv("PIP_CONFIG_FILE", str(config))
        monkeypatch.delenv(certificate)
        monkeypatch.delenv("PIP_INDEX_URL")
        monkeypatch.delenv("PIP_EXTRA_INDEX_URL", raising=False)
        monkeypatch.delenv("PIP_CERT", raising=False)
        monkeypatch.delenv("PIP_TRUSTED_HOST", raising=False)
    routes = []
    child = {}

    class Relay:
        def __init__(self, transport):
            if from_config:
                assert Path(transport.client_cert) == Path.home() / "host.pem"
                assert Path(transport.ca) == Path.home() / "corp-ca.pem"
                assert transport.insecure_hosts == ("mirror.example",)
            else:
                assert transport.client_cert == "host.pem"

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def route(self, url, **kwargs):
            routes.append((url, kwargs["host_index"]))
            return "http://localhost/fixture"

    class Done:
        returncode = 0

        async def communicate(self):
            return b"ok", None

    async def record(*argv, env, **kwargs):
        if installer == "pip":
            assert argv[argv.index("--client-cert") + 1] == ""
            if from_config:
                assert env["https_proxy"] == "http://user:pw@cfg.example:3128"
                assert "--extra-index-url" not in argv
                assert env["PIP_EXTRA_INDEX_URL"] == "http://localhost/fixture"
        child.update(env)
        return Done()

    pad = await _started_pad(tmp_path)
    try:
        monkeypatch.setattr(pad, "_uv", lambda: "uv" if installer == "uv" else None)
        monkeypatch.setattr(local, "IndexProxy", Relay)
        monkeypatch.setattr(asyncio, "create_subprocess_exec", record)
        assert await pad.install_packages(["example-test-package"]) == "ok"
    finally:
        monkeypatch.undo()
        await pad.close()

    assert (index, True) in routes
    assert not any(url == local_wheels for url, _ in routes)
    assert child[prefix + "_FIND_LINKS"] == local_wheels
    assert certificate not in child
    assert certificate not in agent_env({certificate: "host.pem"}, overlay_keys=[certificate])

def test_windows_pip_config_can_select_sources_without_authorizing_a_certificate(tmp_path, monkeypatch):
    from anton.core.backends import sandbox

    system = tmp_path / "system" / "pip" / "pip.ini"
    user = tmp_path / "user" / "pip" / "pip.ini"
    system.parent.mkdir(parents=True)
    user.parent.mkdir(parents=True)
    system.write_text("[global]\nindex-url=https://system.example/simple\nclient-cert=system.pem\n")
    user.write_text("[global]\nindex-url=https://user.example/simple\nproxy=http://user.example:8080\n")
    env = {"PROGRAMDATA": str(system.parents[1]), "APPDATA": str(user.parents[1])}
    monkeypatch.setattr(sandbox.sys, "platform", "win32")
    monkeypatch.setattr(sandbox.Path, "home", classmethod(lambda cls: tmp_path / "home"))
    assert sandbox._pip_config_settings(env) == {}
    explicit = sandbox._pip_config_settings({**env, "PIP_CONFIG_FILE": str(system)})
    assert explicit["PIP_CLIENT_CERT"] == "system.pem"
    choices = sandbox._pip_config_settings(env, installer=True)
    assert choices["PIP_INDEX_URL"] == "https://user.example/simple"
    monkeypatch.setattr(sandbox, "_STARTUP_PIP_SETTINGS", {"PIP_INDEX_URL": "https://system.example/simple"})
    assert sandbox.pip_proxy_setting(env) is None
    assert choices["PIP_PROXY"] == "http://user.example:8080"
    assert sandbox.routed_index_options(
        env, installer="pip", route=lambda *a, **k: pytest.fail("unused host index"),
        server_env=env, always_route={"https://system.example/simple"}, pip_settings=choices,
    ) == ([], set())


def test_workspace_pip_config_overrides_the_venv_without_granting_transport(tmp_path):
    from anton.core.backends import sandbox

    site = tmp_path / "pip.conf"
    site.write_text("[global]\nindex-url=https://site.example/simple\n")
    config = tmp_path / "project.conf"
    config.write_text("[global]\nindex-url=https://project.example/simple\n")
    linked = tmp_path / "chosen.conf"
    linked.symlink_to(config)
    kwargs = dict(installer=True, site_file=site)
    assert sandbox._pip_config_settings({"PIP_CONFIG_FILE": os.devnull}, **kwargs) == {}
    assert sandbox._pip_config_settings({"PIP_CONFIG_FILE": str(linked)}, **kwargs)["PIP_INDEX_URL"] == "https://project.example/simple"


async def test_pip_routes_config_credentials_without_a_client_certificate(tmp_path, monkeypatch):
    from unittest.mock import AsyncMock, MagicMock

    from anton.core.backends import local, sandbox

    primary = "https://reader:fixture-password@packages.example/simple"
    extra = "https://mirror.example/simple?token=fixture-token"
    public = "https://public.example/simple"
    config = tmp_path / "pip.conf"
    config.write_text(f"[global]\nindex-url={primary}\nextra-index-url={public} {extra}\n")
    monkeypatch.setenv("PIP_CONFIG_FILE", str(config))
    for key in ("PIP_INDEX_URL", "PIP_EXTRA_INDEX_URL", "PIP_FIND_LINKS", "PIP_CLIENT_CERT"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(sandbox, "_STARTUP_PIP_SETTINGS", {})
    pad = await _started_pad(tmp_path)
    relay = MagicMock()
    relay.route.side_effect = ["http://127.0.0.1/primary", "http://127.0.0.1/extra"]
    proxy = MagicMock()
    proxy.return_value.__enter__.return_value = relay
    process = SimpleNamespace(returncode=0, communicate=AsyncMock(return_value=(b"ok", None)))
    spawn = AsyncMock(return_value=process)
    try:
        monkeypatch.setattr(pad, "_uv", lambda: None)
        monkeypatch.setattr(local, "IndexProxy", proxy)
        monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
        assert await pad.install_packages(["example-test-package"]) == "ok"
        assert [call.args[0] for call in relay.route.call_args_list] == [primary, extra]
        assert all(not call.kwargs["host_index"] for call in relay.route.call_args_list)
        argv = spawn.call_args.args
        env = spawn.call_args.kwargs["env"]
        assert argv[argv.index("--index-url") + 1] == "http://127.0.0.1/primary"
        assert env["PIP_EXTRA_INDEX_URL"] == f"{public} http://127.0.0.1/extra"
        assert "fixture-password" not in str((argv, env))
        assert "fixture-token" not in str((argv, env))
    finally:
        await pad.close()


def test_pip_environment_overrides_private_config_index():
    from anton.core.backends.sandbox import routed_index_options

    options, moved = routed_index_options(
        {"PIP_INDEX_URL": "https://public.example/simple"},
        installer="pip",
        pip_settings={"PIP_INDEX_URL": "https://reader:fixture-password@packages.example/simple"},
        route=lambda *args, **kwargs: pytest.fail("the overridden index must not be routed"),
    )
    assert (options, moved) == ([], set())


def test_windows_pip_settings_without_a_user_profile(tmp_path, monkeypatch):
    from anton.core.backends import pip_config

    def missing_home(cls):
        raise RuntimeError("Could not determine home directory")

    monkeypatch.setattr(pip_config.sys, "platform", "win32")
    monkeypatch.setattr(Path, "home", classmethod(missing_home))
    site = tmp_path / "pip.ini"
    site.write_text("[global]\nindex-url=https://site.example/simple\n")
    settings = pip_config._pip_config_settings({}, installer=True, site_file=site)
    assert settings == {"PIP_INDEX_URL": "https://site.example/simple"}
