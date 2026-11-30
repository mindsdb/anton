import json
import logging
import os
import subprocess
import sys
import time
from pathlib import Path

import psutil
import pytest

from anton.core.artifacts import backend_record
from anton.core.artifacts.backend_record import (
    find_recorded_process,
    record_path,
    remove_record,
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
    write_record(folder, pid=proc.pid, port=4321, script=script)
    data = json.loads(record_path(folder).read_text())
    assert data == {
        "pid": proc.pid,
        "create_time": psutil.Process(proc.pid).create_time(),
        "port": 4321,
        "script": str(script),
    }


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


def test_a_reused_pid_is_not_matched(folder, spawn, caplog):
    caplog.set_level(logging.INFO, logger=backend_record.__name__)
    script = (folder / "backend.py").resolve()
    proc = spawn(script, cwd=folder)
    _record(folder, pid=proc.pid, create_time=psutil.Process(proc.pid).create_time() - 10,
            port=4321, script=str(script))
    assert find_recorded_process(folder) is None
    assert any(r.levelno == logging.INFO and str(proc.pid) in r.getMessage() for r in caplog.records)


def test_a_script_outside_the_folder_is_not_matched(folder, spawn, tmp_path):
    outside = tmp_path / "other.py"
    outside.write_text(_SLEEPER)
    proc = spawn(outside.resolve(), cwd=tmp_path, port=4321)
    write_record(folder, pid=proc.pid, port=4321, script=outside.resolve())
    assert find_recorded_process(folder) is None


@pytest.mark.parametrize("content", ["not json", "[]", '{"pid": "1"}', '{"pid": 0, "create_time": 1, "port": 1, "script": "x"}'])
def test_a_malformed_record_matches_nothing(folder, content):
    record_path(folder).write_text(content)
    assert find_recorded_process(folder) is None


def test_an_oversized_record_matches_nothing(folder):
    record_path(folder).write_text(" " * 5000)
    assert find_recorded_process(folder) is None


def test_a_dead_pid_matches_nothing(folder):
    _record(folder, pid=_dead_pid(), create_time=time.time(), port=1, script=str(folder / "backend.py"))
    assert find_recorded_process(folder) is None


def test_a_missing_record_matches_nothing(folder):
    assert find_recorded_process(folder) is None


@pytest.mark.skipif(sys.platform == "win32", reason="symlinks need privileges on Windows")
def test_a_symlinked_record_is_not_read(folder, spawn, tmp_path):
    script = (folder / "backend.py").resolve()
    proc = spawn(script, cwd=folder)
    elsewhere = tmp_path / "elsewhere.json"
    elsewhere.write_text(json.dumps({
        "pid": proc.pid, "create_time": psutil.Process(proc.pid).create_time(),
        "port": 4321, "script": str(script),
    }))
    record_path(folder).symlink_to(elsewhere)
    assert find_recorded_process(folder) is None
