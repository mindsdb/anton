"""A cloud turn that cannot close /proc to cell code is refused, never run without it.

Each entry point runs in a subprocess, like the controller runs it, with the fence made to fail.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap

# Accepted by the parser, rejected by the turn, so this error proves the request was read.
_REQUEST = json.dumps({"protocol_version": 99, "conversation_id": "c", "input": "hi"}) + "\n"
_REQUEST_REACHED_THE_TURN = "unsupported cloud turn protocol version"

# Loaded at startup by every Python process of the run, the one the launcher execs included.
_FAILING_FENCE = textwrap.dedent(
    """
    import errno, sys
    import anton.cloud_turn.launcher as launcher

    def fail():
        raise OSError(errno.EPERM, "Operation not permitted")

    launcher.forbid_same_user_access = fail
    sys.platform = {platform!r}
    """
)


def _run(code: str, tmp_path, platform: str = "linux") -> tuple[int, list[dict], str]:
    site = tmp_path / "site"
    site.mkdir()
    (site / "sitecustomize.py").write_text(_FAILING_FENCE.format(platform=platform))
    env = os.environ.copy()
    env["ANTON_CLOUD_WORKSPACE_PATH"] = str(tmp_path)
    env["PYTHONPATH"] = os.pathsep.join(p for p in (str(site), env.get("PYTHONPATH")) if p)
    proc = subprocess.run(
        [sys.executable, "-c", code], input=_REQUEST.encode(), capture_output=True, env=env, timeout=60,
    )
    events = [json.loads(line) for line in proc.stdout.decode().splitlines() if line.strip()]
    return proc.returncode, events, proc.stderr.decode()


def _assert_refused(code: int, events: list[dict], stderr: str) -> None:
    assert code == 1
    assert [e["kind"] for e in events] == ["turn_failed"]
    assert events[0]["error"].startswith("OSError: could not close /proc access to the turn")
    assert _REQUEST_REACHED_THE_TURN not in stderr + events[0]["error"]
    assert "refusing the turn" in stderr


def test_the_launcher_refuses_the_turn_and_neither_hands_it_off_nor_runs_it_directly(tmp_path):
    code, events, stderr = _run(
        "import sys, anton.cloud_turn.launcher as l\n"
        "sys.exit(l.main(['--socket', 'anton-test-no-resident', '--resident-pid', '1']))",
        tmp_path,
    )

    _assert_refused(code, events, stderr)
    assert "running the turn directly" not in stderr


def test_a_turn_the_launcher_runs_directly_refuses_before_reading_its_request(tmp_path):
    """The launcher's fence holds and no resident answers; the turn it execs cannot close /proc."""
    code, events, stderr = _run(
        "import sys, anton.cloud_turn.launcher as l\n"
        "l.forbid_same_user_access = lambda: None\n"
        "sys.exit(l.main(['--socket', 'anton-test-no-resident', '--resident-pid', '1']))",
        tmp_path,
    )

    assert "running the turn directly: no resident process" in stderr
    _assert_refused(code, events, stderr)


def test_off_linux_the_turn_runs_without_the_fence(tmp_path):
    code, events, stderr = _run(
        "import runpy; runpy.run_module('anton.cloud_turn', run_name='__main__')", tmp_path, "darwin",
    )

    assert code == 0
    assert events[-1] == {"kind": "turn_failed", "error": f"ValueError: {_REQUEST_REACHED_THE_TURN}"}
    assert "refusing the turn" not in stderr
