"""An app backend in the AppContainer, reached from the host through the relay.

The tests marked ``windows`` start a real server in the container and run on
the windows-latest CI job. The others check the command on any platform.
"""

from __future__ import annotations

import ctypes
import os
import socket
import subprocess
import sys
import textwrap
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from anton.core.backends import appcontainer, appcontainer_relay
from anton.core.backends.appcontainer import AppContainerSandbox
from anton.core.backends.seatbelt import SeatbeltUnavailable

windows = pytest.mark.skipif(sys.platform != "win32", reason="AppContainer is Windows only")

AGENT_BASICS = {"SYSTEMROOT", "SYSTEMDRIVE", "WINDIR", "PATH", "PATHEXT", "COMSPEC", "USERPROFILE",
                "USERNAME", "APPDATA", "LOCALAPPDATA", "PROGRAMDATA", "HOMEDRIVE", "HOMEPATH"}

#: Answers GET with its own pid and echoes a POST body. Waits ``delay`` seconds
#: before it listens, so a test can look at the public port meanwhile.
BACKEND = textwrap.dedent("""
    import http.server, os, sys, time

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self._send(str(os.getpid()).encode())

        def do_POST(self):
            self._send(self.rfile.read(int(self.headers["Content-Length"])))

        def _send(self, body):
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    port, delay = int(sys.argv[sys.argv.index("--port") + 1]), float(sys.argv[1])
    time.sleep(delay)
    http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
""")


@pytest.fixture
def sandbox(tmp_path):
    project, private, denied = tmp_path / "project", tmp_path / "private", tmp_path / "cowork-home"
    for folder in (project, private, denied):
        folder.mkdir()
    (project / "backend.py").write_text(BACKEND)
    return AppContainerSandbox(project_dir=project, private_dir=private, denied_roots=(denied,))


def test_wrap_server_starts_the_launcher_with_both_ports(sandbox, monkeypatch):
    monkeypatch.setattr(appcontainer.sys, "platform", "win32")
    monkeypatch.setattr(appcontainer, "_grant", lambda path, rights, name: None)
    monkeypatch.setattr(appcontainer, "_grant_one", lambda path, ace, name: None)
    program = str(Path(sys.executable).resolve())
    argv = sandbox.wrap_server([program, "backend.py", "--port", "2"], public_port=1, inner_port=2)
    relay = str(sandbox.startup_dir / "_anton_relay.py")
    assert argv[:11] == [sys.executable, "-I", "-m", "anton.core.backends.appcontainer",
                         "--serve", "1", "2", relay, "--container", sandbox.container_name, "--"]
    assert argv[11:] == [program, "backend.py", "--port", "2"]


def test_prepare_writes_the_relay_s_inner_end(sandbox):
    try:
        sandbox.prepare()
    except SeatbeltUnavailable:
        pass  # Off Windows, after writing its files.
    script = sandbox.startup_dir / "_anton_relay.py"
    assert script.read_text() == appcontainer_relay.INNER_RELAY
    compile(script.read_text(), str(script), "exec")


def test_the_launcher_refuses_a_malformed_serve(capsys):
    assert appcontainer.main(["--serve", "x", "2", "relay.py", "--container", "c", "--", "p"]) == 2
    assert appcontainer.main(["--serve", "1", "2", "relay.py", "--container", "c"]) == 2
    assert appcontainer.main(["--serve", "1", "2", "relay.py", "--", "p"]) == 2


# ----------------------------------------------------------------- in the container


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def start_backend(sandbox: AppContainerSandbox, *, delay: float = 0) -> tuple[subprocess.Popen, int]:
    sandbox.prepare()
    public, inner = free_port(), free_port()
    argv = sandbox.wrap_server(
        [str(Path(sys.executable).resolve()), "backend.py", str(delay), "--port", str(inner)],
        public_port=public, inner_port=inner,
    )
    env = sandbox.child_env({k: v for k, v in os.environ.items() if k.upper() in AGENT_BASICS})
    return subprocess.Popen(argv, cwd=sandbox.project_dir, env=env), public


def accepts(port: int) -> bool:
    try:
        socket.create_connection(("127.0.0.1", port), timeout=0.5).close()
        return True
    except OSError:
        return False


def wait_for(port: int, timeout: float = 60) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if accepts(port):
            return
        time.sleep(0.2)
    pytest.fail(f"nothing answered on {port}")


def get(port: int, data: bytes | None = None) -> bytes:
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/", data=data, timeout=30) as response:
        return response.read()


@windows
def test_a_backend_in_the_container_answers_at_the_public_port(sandbox):
    launcher, public = start_backend(sandbox)
    try:
        wait_for(public)
        assert get(public).isdigit()
        body = os.urandom(1 << 20)
        assert get(public, body) == body
    finally:
        launcher.kill()
        launcher.wait()


@windows
def test_the_relay_carries_many_connections_at_once(sandbox):
    launcher, public = start_backend(sandbox)
    try:
        wait_for(public)
        bodies = [os.urandom(64 << 10) for _ in range(24)]
        with ThreadPoolExecutor(12) as pool:
            assert list(pool.map(lambda body: get(public, body), bodies)) == bodies
    finally:
        launcher.kill()
        launcher.wait()


@windows
def test_the_public_port_opens_only_once_the_backend_listens(sandbox):
    launcher, public = start_backend(sandbox, delay=4)
    try:
        time.sleep(1.5)
        assert not accepts(public)
        wait_for(public)
        assert get(public).isdigit()
    finally:
        launcher.kill()
        launcher.wait()


@windows
def test_killing_the_launcher_ends_the_backend_and_closes_the_port(sandbox):
    launcher, public = start_backend(sandbox)
    wait_for(public)
    pid = int(get(public))
    launcher.kill()
    launcher.wait()

    # Windows can still accept on the port for a moment while the killed
    # backend's sockets are torn down, so give it the same grace as the process.
    deadline = time.time() + 10
    while accepts(public) and time.time() < deadline:
        time.sleep(0.2)
    assert not accepts(public)
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.OpenProcess.restype = ctypes.c_void_p
    deadline = time.time() + 10
    while time.time() < deadline:
        handle = k32.OpenProcess(0x1000 | 0x00100000, False, pid)  # QUERY_LIMITED | SYNCHRONIZE
        if not handle:
            return
        still_running = k32.WaitForSingleObject(ctypes.c_void_p(handle), 0) == 0x102  # WAIT_TIMEOUT
        k32.CloseHandle(ctypes.c_void_p(handle))
        if not still_running:
            return
        time.sleep(0.2)
    pytest.fail("the backend outlived the launcher")


@windows
async def test_anton_s_backend_launcher_serves_a_backend_from_the_container(sandbox):
    """The path Cowork takes: launch_artifact_backend picks the ports, wraps, health-checks and records."""
    from types import SimpleNamespace

    from anton.core.artifacts.backend_launcher import launch_artifact_backend

    folder = sandbox.project_dir / "artifacts" / "app"
    folder.mkdir(parents=True)
    (folder / "backend.py").write_text(BACKEND.replace("float(sys.argv[1])", "0.0"))

    class Pool:
        seatbelt_sandbox = sandbox

        async def venv_python(self, slug):
            return str(Path(sys.executable).resolve())

        async def get_or_create(self, slug):
            return SimpleNamespace()

    tracked: dict = {}
    result = await launch_artifact_backend(
        slug="app", artifact_folder=folder, scratchpad_pool=Pool(), tracked_backends=tracked, ds_env={},
    )
    assert isinstance(result, dict), result
    try:
        assert get(result["port"]).isdigit()
    finally:
        result["proc"].kill()
        await result["proc"].wait()
