"""A cloud turn that cannot close /proc to cell code is refused, never run without it.

Each entry point runs in a subprocess, like the controller runs it, with the fence made to fail.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap

# Accepted by the parser, rejected by the turn, so this error would prove the request was read.
_REQUEST = json.dumps({"protocol_version": 99, "conversation_id": "c", "input": "hi"}) + "\n"
_REQUEST_REACHED_THE_TURN = "unsupported cloud turn protocol version"

_FAILING_FENCE = textwrap.dedent(
    """
    import errno, sys
    import anton.cloud_turn.launcher as launcher
    import anton.cloud_turn.__main__ as entry

    def fail():
        raise OSError(errno.EPERM, "Operation not permitted")

    launcher.forbid_same_user_access = fail
    entry.forbid_same_user_access = fail
    sys.platform = "linux"
    """
)


def _run(code: str, workspace) -> tuple[int, list[dict], str]:
    env = os.environ.copy()
    env["ANTON_CLOUD_WORKSPACE_PATH"] = str(workspace)
    proc = subprocess.run(
        [sys.executable, "-c", _FAILING_FENCE + code],
        input=_REQUEST.encode(), capture_output=True, env=env, timeout=60,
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
        "sys.exit(launcher.main(['--socket', 'anton-test-no-resident', '--resident-pid', '1']))", tmp_path,
    )

    _assert_refused(code, events, stderr)
    assert "running the turn directly" not in stderr


def test_a_turn_run_directly_refuses_before_reading_its_request(tmp_path):
    """The launcher's fallback execs this entry point, so it covers that path too."""
    code, events, stderr = _run("sys.exit(entry.main())", tmp_path)

    _assert_refused(code, events, stderr)
