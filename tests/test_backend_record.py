import asyncio
import json
import logging
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import psutil
import pytest

from anton.core.artifacts import backend_record
from anton.core.artifacts.backend_record import (
    _start_time,
    find_recorded_process,
    record_path,
    remove_record,
    stop_process_tree,
    write_record,
)

_SLEEPER = "import sys, time; time.sleep(300)\n"


@pytest.fixture
def folder(tmp_path):
    path = tmp_path / "app"
    path.mkdir()
    (path / "backend.py").write_text(_SLEEPER)
    return path


@pytest.fixture
def spawn():
    procs: list[subprocess.Popen] = []

    def _spawn(script: Path, *, cwd: Path, port: int = 4321) -> subprocess.Popen:
        proc = subprocess.Popen([sys.executable, str(script), "--port", str(port)], cwd=str(cwd))
        procs.append(proc)
        return proc

    yield _spawn
    for proc in procs:
        proc.kill()
        proc.wait()


def _dead_pid() -> int:
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    return proc.pid


def _record(folder: Path, **fields) -> None:
    record_path(folder).write_text(json.dumps(fields))


def test_write_record_stores_the_process_identity(folder, spawn):
    script = (folder / "backend.py").resolve()
    proc = spawn(script, cwd=folder)
    write_record(folder, pid=proc.pid, port=4321, script=script, extra_args=["--team", "north"], code="abc", health_timeout=45)
    data = json.loads(record_path(folder).read_text())
    assert data == {
        "pid": proc.pid,
        "start_time": _start_time(psutil.Process(proc.pid)),
        "port": 4321,
        "script": str(script),
        "extra_args": ["--team", "north"],
        "code": "abc",
        "health_timeout": 45,
    }
    found = find_recorded_process(folder)
    assert (found.extra_args, found.code, found.health_timeout) == (("--team", "north"), "abc", 45)


def test_an_older_record_still_finds_the_backend(folder, spawn):
    """Records written before the arguments and the code were kept have no such fields."""
    script = (folder / "backend.py").resolve()
    proc = spawn(script, cwd=folder)
    _record(folder, pid=proc.pid, start_time=_start_time(psutil.Process(proc.pid)), port=4321, script=str(script))
    found = find_recorded_process(folder)
    assert (found.extra_args, found.code, found.health_timeout) == ((), "", 0)


@pytest.mark.parametrize("length, kept", [(5_000, True), (100_000, False)])
def test_long_arguments_never_hide_the_backend(folder, spawn, length, kept):
    script = (folder / "backend.py").resolve()
    proc = spawn(script, cwd=folder)
    write_record(folder, pid=proc.pid, port=4321, script=script, extra_args=["x" * length])
    found = find_recorded_process(folder)
    assert found.process.pid == proc.pid
    assert bool(found.extra_args) is kept


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="psutil derives create_time from /proc/stat btime on Linux only")
def test_a_wall_clock_step_does_not_hide_the_recorded_backend(folder, spawn, monkeypatch):
    """psutil re-reads the boot time on every create_time() call; a clock
    step moves it, and the record must still match its own process."""
    script = (folder / "backend.py").resolve()
    proc = spawn(script, cwd=folder)
    write_record(folder, pid=proc.pid, port=4321, script=script)
    real_boot_time = psutil._pslinux.boot_time
    monkeypatch.setattr(psutil._pslinux, "boot_time", lambda: real_boot_time() + 5)

    found = find_recorded_process(folder)

    assert found is not None and found.process.pid == proc.pid


def test_write_record_for_an_exited_process_writes_nothing(folder, caplog):
    caplog.set_level(logging.DEBUG, logger=backend_record.__name__)
    write_record(folder, pid=_dead_pid(), port=1, script=folder / "backend.py")
    assert not record_path(folder).exists()
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


@pytest.mark.skipif(sys.platform == "win32", reason="symlinks need privileges on Windows")
def test_write_record_replaces_a_symlink_without_touching_its_target(folder, spawn, tmp_path):
    target = tmp_path / "outside.txt"
    target.write_text("keep")
    record_path(folder).symlink_to(target)
    script = (folder / "backend.py").resolve()
    proc = spawn(script, cwd=folder)
    write_record(folder, pid=proc.pid, port=4321, script=script)
    assert target.read_text() == "keep"
    assert not record_path(folder).is_symlink()
    assert json.loads(record_path(folder).read_text())["pid"] == proc.pid


def test_remove_record_tolerates_a_missing_file(folder):
    remove_record(folder)
    _record(folder, pid=1)
    remove_record(folder)
    assert not record_path(folder).exists()


def test_finds_the_folders_backend_by_cwd(folder, spawn):
    script = (folder / "backend.py").resolve()
    proc = spawn(script, cwd=folder)
    write_record(folder, pid=proc.pid, port=4321, script=script)
    found = find_recorded_process(folder)
    assert found is not None
    assert found.process.pid == proc.pid and found.port == 4321


def test_finds_a_backend_that_left_its_folder_by_cmdline(folder, spawn, tmp_path):
    script = (folder / "backend.py").resolve()
    proc = spawn(script, cwd=tmp_path, port=4321)
    write_record(folder, pid=proc.pid, port=4321, script=script)
    assert find_recorded_process(folder).process.pid == proc.pid


def test_cmdline_match_needs_the_recorded_port(folder, spawn, tmp_path):
    script = (folder / "backend.py").resolve()
    proc = spawn(script, cwd=tmp_path, port=4321)
    write_record(folder, pid=proc.pid, port=9999, script=script)
    assert find_recorded_process(folder) is None


def test_a_copied_record_does_not_match_the_original_backend(folder, spawn, tmp_path):
    script = (folder / "backend.py").resolve()
    proc = spawn(script, cwd=folder)
    write_record(folder, pid=proc.pid, port=4321, script=script)
    copy = tmp_path / "copy"
    copy.mkdir()
    (copy / "backend.py").write_text(_SLEEPER)
    record_path(copy).write_bytes(record_path(folder).read_bytes())
    assert find_recorded_process(copy) is None


@pytest.mark.parametrize("start_time", ["NaN", "Infinity"])
def test_a_non_finite_start_time_is_not_matched(folder, spawn, start_time):
    script = (folder / "backend.py").resolve()
    proc = spawn(script, cwd=folder)
    record_path(folder).write_text(
        '{"pid": %d, "start_time": %s, "port": 4321, "script": %s}' % (proc.pid, start_time, json.dumps(str(script)))
    )
    assert find_recorded_process(folder) is None


def test_a_reused_pid_is_not_matched(folder, spawn, caplog):
    caplog.set_level(logging.INFO, logger=backend_record.__name__)
    script = (folder / "backend.py").resolve()
    proc = spawn(script, cwd=folder)
    _record(folder, pid=proc.pid, start_time=_start_time(psutil.Process(proc.pid)) - 10,
            port=4321, script=str(script))
    assert find_recorded_process(folder) is None
    assert any(r.levelno == logging.INFO and str(proc.pid) in r.getMessage() for r in caplog.records)


def test_a_symlink_loop_in_the_recorded_script_matches_nothing(folder, spawn, tmp_path, monkeypatch):
    script = (folder / "backend.py").resolve()
    proc = spawn(script, cwd=tmp_path, port=4321)
    write_record(folder, pid=proc.pid, port=4321, script=script)
    original = Path.resolve

    def resolve(self, *args, **kwargs):
        if self == script:
            raise RuntimeError("Symlink loop")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", resolve)
    assert find_recorded_process(folder) is None


@pytest.mark.parametrize("error", [psutil.Error("partial read"), OSError("partial read")])
def test_an_unreadable_cmdline_matches_nothing(folder, spawn, tmp_path, monkeypatch, error):
    script = (folder / "backend.py").resolve()
    proc = spawn(script, cwd=tmp_path, port=4321)
    write_record(folder, pid=proc.pid, port=4321, script=script)

    def cmdline(self):
        raise error

    monkeypatch.setattr(psutil.Process, "cmdline", cmdline)
    assert find_recorded_process(folder) is None


def test_a_script_outside_the_folder_is_not_matched(folder, spawn, tmp_path):
    outside = tmp_path / "other.py"
    outside.write_text(_SLEEPER)
    proc = spawn(outside.resolve(), cwd=tmp_path, port=4321)
    write_record(folder, pid=proc.pid, port=4321, script=outside.resolve())
    assert find_recorded_process(folder) is None


@pytest.mark.parametrize("content", ["not json", "[]", '{"pid": "1"}', '{"pid": 1, "start_time": NaN, "port": 1, "script": "x"}', '{"pid": 1, "start_time": Infinity, "port": 1, "script": "x"}', '{"pid": 0, "start_time": 1, "port": 1, "script": "x"}'])
def test_a_malformed_record_matches_nothing(folder, content):
    record_path(folder).write_text(content)
    assert find_recorded_process(folder) is None


def test_an_oversized_record_matches_nothing(folder):
    record_path(folder).write_text(" " * 5000)
    assert find_recorded_process(folder) is None


def test_a_dead_pid_matches_nothing(folder):
    _record(folder, pid=_dead_pid(), start_time=time.time(), port=1, script=str(folder / "backend.py"))
    assert find_recorded_process(folder) is None


def test_a_missing_record_matches_nothing(folder):
    assert find_recorded_process(folder) is None


@pytest.mark.skipif(sys.platform == "win32", reason="symlinks need privileges on Windows")
def test_a_symlinked_record_is_not_read(folder, spawn, tmp_path):
    script = (folder / "backend.py").resolve()
    proc = spawn(script, cwd=folder)
    elsewhere = tmp_path / "elsewhere.json"
    elsewhere.write_text(json.dumps({
        "pid": proc.pid, "start_time": _start_time(psutil.Process(proc.pid)),
        "port": 4321, "script": str(script),
    }))
    record_path(folder).symlink_to(elsewhere)
    assert find_recorded_process(folder) is None


posix_only = pytest.mark.skipif(os.name != "posix", reason="signals and reaping are POSIX semantics")


@posix_only
async def test_stopping_an_asyncio_child_leaves_its_exit_status_to_asyncio(caplog):
    """Called on the loop thread. With the pidfd child watcher (Linux 5.3+)
    asyncio then cannot reap first, so a waitpid in stop_process_tree would
    always win and asyncio would report 255. macOS uses a threaded watcher,
    where this only catches the regression some of the time."""
    caplog.set_level(logging.WARNING, logger="asyncio")
    proc = await asyncio.create_subprocess_exec(sys.executable, "-c", "import time; time.sleep(300)")
    await asyncio.sleep(0.2)

    assert stop_process_tree(psutil.Process(proc.pid)) is True

    assert await proc.wait() == -signal.SIGTERM
    assert "exit status already read" not in caplog.text


@posix_only
def test_a_process_that_ignores_sigterm_is_killed():
    proc = subprocess.Popen(
        [sys.executable, "-c",
         "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); print('ready', flush=True); time.sleep(300)"],
        stdout=subprocess.PIPE, text=True,
    )
    try:
        assert proc.stdout.readline().strip() == "ready"
        assert stop_process_tree(psutil.Process(proc.pid), timeout=0.5) is True
        assert proc.wait(timeout=5) == -signal.SIGKILL
    finally:
        proc.stdout.close()


def test_descendants_are_stopped_with_the_process(tmp_path):
    child_pid_file = tmp_path / "child.pid"
    proc = subprocess.Popen([
        sys.executable, "-c",
        "import subprocess, sys, time\n"
        "c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(300)'])\n"
        f"open({str(child_pid_file)!r}, 'w').write(str(c.pid))\n"
        "time.sleep(300)\n",
    ])
    deadline = time.monotonic() + 10
    while not child_pid_file.exists() or not child_pid_file.read_text():
        assert time.monotonic() < deadline
        time.sleep(0.05)
    child_pid = int(child_pid_file.read_text())

    assert stop_process_tree(psutil.Process(proc.pid)) is True
    proc.wait(timeout=5)
    assert not _alive(child_pid)


def test_an_exited_process_counts_as_stopped():
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    target = psutil.Process(proc.pid)
    proc.wait()
    assert stop_process_tree(target) is True


@posix_only
def test_a_process_it_may_not_signal_is_reported_as_running(monkeypatch):
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(300)"])
    try:
        def denied(self):
            raise psutil.AccessDenied(self.pid)

        monkeypatch.setattr(psutil.Process, "terminate", denied)
        monkeypatch.setattr(psutil.Process, "kill", denied)
        assert stop_process_tree(psutil.Process(proc.pid), timeout=0.3) is False
    finally:
        monkeypatch.undo()
        proc.kill()
        proc.wait()


def _alive(pid: int) -> bool:
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        try:
            if psutil.Process(pid).status() == psutil.STATUS_ZOMBIE:
                return False
        except psutil.NoSuchProcess:
            return False
        time.sleep(0.05)
    return True
