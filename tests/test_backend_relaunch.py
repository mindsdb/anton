import asyncio
import json
import logging
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import psutil
import pytest

from anton.core.artifacts import backend_launcher, backend_record
from anton.core.artifacts.backend_launcher import launch_artifact_backend
from anton.core.artifacts.backend_record import record_path, stop_process_tree

BACKEND = '''
import argparse, http.server, os, subprocess, sys, time
here = os.path.dirname(os.path.abspath(__file__))
VERSION = open(os.path.join(here, "version.txt")).read().strip()
if os.path.exists(os.path.join(here, "spawn_child")):
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(300)"])
    with open(os.path.join(here, "child-" + VERSION + ".pid"), "w") as f:
        f.write(str(child.pid))
parser = argparse.ArgumentParser()
parser.add_argument("--port", type=int)
args = parser.parse_args()
if os.path.exists(os.path.join(here, "chdir_away")):
    os.chdir(os.path.dirname(here))
if os.path.exists(os.path.join(here, "never_ready")):
    time.sleep(300)
if os.path.exists(os.path.join(here, "exit_now")):
    raise SystemExit(3)

class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        body = (VERSION + " " + str(os.getpid())).encode()
        self.send_response(200)
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass

http.server.HTTPServer(("127.0.0.1", args.port), Handler).serve_forever()
'''


class _PoolWithHostPython:
    async def venv_python(self, slug):
        return sys.executable

    async def get_or_create(self, slug):
        return object()


@pytest.fixture
def artifact(tmp_path):
    folder = tmp_path / "app"
    folder.mkdir()
    (folder / "backend.py").write_text(BACKEND)
    return folder


@pytest.fixture
async def leftovers():
    """Backends (asyncio processes) and other processes (psutil.Process, see
    _track_pid) to stop after the test, whatever it asserted. Async so asyncio
    reaps the backends it launched."""
    items: list = []
    yield items
    for item in items:
        is_backend = isinstance(item, asyncio.subprocess.Process)
        if is_backend and item.returncode is not None:
            continue  # already reaped; its pid may belong to something else now
        try:
            target = psutil.Process(item.pid) if is_backend else item
        except psutil.NoSuchProcess:
            target = None
        if target is not None:
            await asyncio.to_thread(stop_process_tree, target, timeout=1)
        if is_backend:
            await item.wait()


def _track_pid(leftovers: list, pid: int) -> None:
    """Pin ``pid`` to its process now, so teardown never signals a later
    process that reused the pid."""
    try:
        leftovers.append(psutil.Process(pid))
    except psutil.NoSuchProcess:
        pass


async def _launch(folder: Path, version: str, leftovers: list, *, tracked=None, **kwargs):
    (folder / "version.txt").write_text(version)
    result = await launch_artifact_backend(
        slug=folder.name,
        artifact_folder=folder,
        scratchpad_pool=_PoolWithHostPython(),
        tracked_backends={} if tracked is None else tracked,
        **kwargs,
    )
    if isinstance(result, dict):
        leftovers.append(result["proc"])
    return result


def _answer(port: int) -> str | None:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=1) as response:
            return response.read().decode()
    except OSError:
        return None


def _gone_soon(pid: int, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            if psutil.Process(pid).status() == psutil.STATUS_ZOMBIE:
                return True
        except psutil.NoSuchProcess:
            return True
        time.sleep(0.05)
    return False


def _recorded_pid(folder: Path) -> int:
    return json.loads(record_path(folder).read_text())["pid"]


# The new backend may get the old one's port back from the OS, so "the old
# backend is stopped" is checked on its pid, never on its port.


async def test_a_relaunch_from_another_session_stops_the_previous_backend(artifact, leftovers):
    first = await _launch(artifact, "v1", leftovers)
    second = await _launch(artifact, "v2", leftovers)

    assert _gone_soon(first["pid"])
    assert _answer(second["port"]).startswith("v2 ")
    assert _recorded_pid(artifact) == second["pid"]


async def test_a_relaunch_in_the_same_session_leaves_the_exit_status_to_asyncio(artifact, leftovers, caplog):
    caplog.set_level(logging.WARNING, logger="asyncio")
    tracked: dict[str, dict] = {}
    first = await _launch(artifact, "v1", leftovers, tracked=tracked)
    second = await _launch(artifact, "v2", leftovers, tracked=tracked)

    assert _gone_soon(first["pid"])
    assert _answer(second["port"]).startswith("v2 ")
    assert _recorded_pid(artifact) == second["pid"]
    assert first["proc"].returncode not in (None, 255)
    assert "exit status already read" not in caplog.text


async def test_a_copied_folder_does_not_stop_the_original_backend(artifact, leftovers, tmp_path):
    original = await _launch(artifact, "v1", leftovers)
    copy = tmp_path / "copy"
    shutil.copytree(artifact, copy)

    copied = await _launch(copy, "v1-copy", leftovers)

    assert _answer(original["port"]).startswith("v1 ")
    assert _answer(copied["port"]).startswith("v1-copy ")
    assert _recorded_pid(artifact) == original["pid"]
    assert _recorded_pid(copy) == copied["pid"]


async def test_a_record_with_another_start_time_is_left_alone(artifact, leftovers):
    first = await _launch(artifact, "v1", leftovers)
    data = json.loads(record_path(artifact).read_text())
    data["start_time"] -= 10
    record_path(artifact).write_text(json.dumps(data))

    second = await _launch(artifact, "v2", leftovers)

    assert _answer(first["port"]).startswith("v1 ")
    assert _recorded_pid(artifact) == second["pid"]


@pytest.mark.parametrize("content", ["not json", "dead-pid"])
async def test_a_stale_or_broken_record_does_not_block_a_launch(artifact, leftovers, content):
    if content == "dead-pid":
        proc = await asyncio.create_subprocess_exec(sys.executable, "-c", "pass")
        await proc.wait()
        content = json.dumps({"pid": proc.pid, "start_time": time.time(), "port": 1,
                              "script": str((artifact / "backend.py").resolve())})
    record_path(artifact).write_text(content)

    result = await _launch(artifact, "v1", leftovers)

    assert _answer(result["port"]).startswith("v1 ")
    assert _recorded_pid(artifact) == result["pid"]


@pytest.mark.skipif(sys.platform == "win32", reason="symlinks need privileges on Windows")
async def test_a_symlinked_record_is_replaced_and_its_target_kept(artifact, leftovers, tmp_path):
    target = tmp_path / "outside.txt"
    target.write_text("keep")
    record_path(artifact).symlink_to(target)

    result = await _launch(artifact, "v1", leftovers)

    assert target.read_text() == "keep"
    assert not record_path(artifact).is_symlink()
    assert _recorded_pid(artifact) == result["pid"]


async def test_the_previous_backends_children_are_stopped(artifact, leftovers):
    (artifact / "spawn_child").touch()
    first = await _launch(artifact, "v1", leftovers)
    child_pid = int((artifact / "child-v1.pid").read_text())
    _track_pid(leftovers, child_pid)

    second = await _launch(artifact, "v2", leftovers)
    _track_pid(leftovers, int((artifact / "child-v2.pid").read_text()))

    assert _gone_soon(first["pid"])
    assert _gone_soon(child_pid)
    assert _answer(second["port"]).startswith("v2 ")


async def test_a_backend_that_changed_directory_is_still_stopped(artifact, leftovers):
    (artifact / "chdir_away").touch()
    first = await _launch(artifact, "v1", leftovers)

    await _launch(artifact, "v2", leftovers)

    assert _gone_soon(first["pid"])


async def test_a_launch_that_never_gets_ready_leaves_nothing_running(artifact, leftovers):
    first = await _launch(artifact, "v1", leftovers)
    (artifact / "spawn_child").touch()
    (artifact / "never_ready").touch()

    result = await _launch(artifact, "v2", leftovers, health_timeout=2.0)

    assert isinstance(result, str) and "did not become ready" in result
    assert _gone_soon(first["pid"])
    child_pid = int((artifact / "child-v2.pid").read_text())
    _track_pid(leftovers, child_pid)
    assert _gone_soon(child_pid)
    assert not record_path(artifact).exists()


async def test_an_early_exit_logs_no_record_warning(artifact, leftovers, caplog):
    caplog.set_level(logging.WARNING)
    (artifact / "exit_now").touch()

    result = await _launch(artifact, "v1", leftovers)

    assert isinstance(result, str) and "exited early" in result
    assert not record_path(artifact).exists()
    assert not [r for r in caplog.records if "record" in r.getMessage()]


async def test_parallel_launches_of_one_folder_leave_one_backend(artifact, leftovers):
    (artifact / "version.txt").write_text("v")
    results = await asyncio.gather(*(
        launch_artifact_backend(
            slug=artifact.name, artifact_folder=artifact,
            scratchpad_pool=_PoolWithHostPython(), tracked_backends={},
        )
        for _ in range(2)
    ))
    leftovers.extend(r["proc"] for r in results)

    # Counted by pid: the second backend may get the first one's port back.
    alive = [r for r in results if not _gone_soon(r["pid"], timeout=0.5)]
    assert len(alive) == 1
    assert _recorded_pid(artifact) == alive[0]["pid"]
    assert _answer(alive[0]["port"]) is not None


def test_folder_locks_are_per_event_loop(artifact):
    """asyncio.Lock binds to a loop only when a task has to wait for it, so each
    run makes two tasks contend; a module-wide lock reused from the second loop
    would then raise RuntimeError."""
    async def contend():
        async def hold():
            async with backend_launcher._folder_lock(artifact):
                await asyncio.sleep(0.05)

        await asyncio.gather(hold(), hold())

    for _ in range(2):
        loop = asyncio.new_event_loop()
        try:
            loop.run_until_complete(contend())
        finally:
            loop.close()


def test_closed_loops_do_not_keep_their_folder_locks(artifact):
    """A lock that was waited on references its loop, which would keep the
    loop's table alive under the weak key forever."""
    async def contend():
        async def hold():
            async with backend_launcher._folder_lock(artifact):
                await asyncio.sleep(0.01)

        await asyncio.gather(hold(), hold())

    for _ in range(3):
        loop = asyncio.new_event_loop()
        try:
            loop.run_until_complete(contend())
        finally:
            loop.close()

    last = asyncio.new_event_loop()
    try:
        last.run_until_complete(contend())
    finally:
        last.close()
    # Taking a lock in `last` dropped every loop closed before it.
    assert [loop for loop in backend_launcher._FOLDER_LOCKS if loop.is_closed()] == [last]


class _PoolCountingInstalls(_PoolWithHostPython):
    """Installs take a while and record how many ran at once."""

    def __init__(self, stats: dict):
        self.stats = stats

    async def get_or_create(self, slug):
        return self

    async def install_packages(self, packages):
        self.stats["active"] += 1
        self.stats["peak"] = max(self.stats["peak"], self.stats["active"])
        await asyncio.sleep(0.2)
        self.stats["active"] -= 1
        return "Installed " + " ".join(packages)


async def test_requirements_installs_of_one_folder_do_not_overlap(artifact, leftovers):
    """The agent's and the preview's pools install into the same venv."""
    (artifact / "version.txt").write_text("v")
    (artifact / "requirements.txt").write_text("requests\n")
    stats = {"active": 0, "peak": 0}

    results = await asyncio.gather(*(
        launch_artifact_backend(
            slug=artifact.name, artifact_folder=artifact,
            scratchpad_pool=_PoolCountingInstalls(stats), tracked_backends={},
        )
        for _ in range(2)
    ))
    leftovers.extend(r["proc"] for r in results)

    assert stats["peak"] == 1


async def test_an_unexpected_lookup_error_does_not_fail_the_launch(artifact, leftovers, monkeypatch):
    record_path(artifact).write_text("junk")

    def boom(folder):
        raise RuntimeError("lookup failed")

    monkeypatch.setattr(backend_launcher.backend_record, "find_recorded_process", boom)
    result = await _launch(artifact, "v1", leftovers)

    assert isinstance(result, dict)
    assert _recorded_pid(artifact) == result["pid"]


async def test_the_record_is_kept_while_the_previous_backend_still_runs(artifact, leftovers, monkeypatch):
    first = await _launch(artifact, "v1", leftovers)
    monkeypatch.setattr(backend_launcher.backend_record, "stop_process_tree", lambda *a, **k: False)

    await backend_launcher._stop_previous(artifact.name, artifact, {})

    assert _recorded_pid(artifact) == first["pid"]
    monkeypatch.undo()
    await backend_launcher._stop_previous(artifact.name, artifact, {})
    assert not record_path(artifact).exists()


async def test_a_foreign_tracked_entry_is_not_awaited(artifact, leftovers):
    sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(300)"])
    try:
        tracked = {artifact.name: {"proc": sleeper, "port": 1}}
        result = await _launch(artifact, "v1", leftovers, tracked=tracked)

        assert isinstance(result, dict)
        assert sleeper.wait(timeout=5) is not None
    finally:
        sleeper.kill()
        sleeper.wait()


async def test_a_preview_reuses_the_folders_running_backend(artifact, leftovers):
    first = await _launch(artifact, "v1", leftovers)

    preview = await _launch(artifact, "v2", leftovers, reuse_running=True)

    assert preview["reused"] is True and preview["proc"] is None
    assert preview["pid"] == first["pid"] and preview["port"] == first["port"]
    assert _answer(first["port"]).startswith("v1 ")
    assert _recorded_pid(artifact) == first["pid"]


async def test_a_preview_starts_a_backend_when_none_is_recorded(artifact, leftovers):
    result = await _launch(artifact, "v1", leftovers, reuse_running=True)

    assert result["reused"] is False
    assert _answer(result["port"]).startswith("v1 ")
    assert _recorded_pid(artifact) == result["pid"]


async def test_a_preview_restarts_a_recorded_backend_that_does_not_answer(artifact, leftovers):
    silent = await asyncio.create_subprocess_exec(
        sys.executable, "-c", "import time; time.sleep(300)", cwd=str(artifact)
    )
    leftovers.append(silent)
    await asyncio.sleep(0.2)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        closed_port = probe.getsockname()[1]
    backend_record.write_record(
        artifact, pid=silent.pid, port=closed_port, script=(artifact / "backend.py").resolve()
    )

    result = await _launch(artifact, "v1", leftovers, reuse_running=True)

    assert result["reused"] is False
    assert _gone_soon(silent.pid)
    assert _answer(result["port"]).startswith("v1 ")


async def test_a_preview_waiting_behind_the_agent_keeps_the_agents_backend(artifact, leftovers):
    """The agent's launch holds the folder lock through its health check; a
    preview that waited on it must not stop the backend the agent returns."""
    (artifact / "version.txt").write_text("agent")

    async def agent():
        return await launch_artifact_backend(
            slug=artifact.name, artifact_folder=artifact,
            scratchpad_pool=_PoolWithHostPython(), tracked_backends={},
        )

    async def preview():
        await asyncio.sleep(0.05)  # starts while the agent's launch holds the lock
        return await launch_artifact_backend(
            slug=artifact.name, artifact_folder=artifact,
            scratchpad_pool=_PoolWithHostPython(), tracked_backends={}, reuse_running=True,
        )

    agent_result, preview_result = await asyncio.gather(agent(), preview())
    leftovers.append(agent_result["proc"])

    assert preview_result["reused"] is True
    assert preview_result["pid"] == agent_result["pid"]
    assert _answer(agent_result["port"]).startswith("agent ")
