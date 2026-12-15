"""The kill-on-close job that a worktree chat's app backends share on Windows
when no sandbox runs them (``WorktreeBackendOwner``).

Real processes in a real job object; these run on the windows-latest CI job.
"""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys

import psutil
import pytest

windows = pytest.mark.skipif(sys.platform != "win32", reason="job objects are Windows only")

_SLEEPER = "import time; time.sleep(60)"


def _stop(process: psutil.Process | None) -> None:
    if process is None:
        return
    try:
        process.kill()
    except psutil.NoSuchProcess:
        pass


@windows
def test_stopping_the_job_ends_a_grandchild_whose_parent_already_exited():
    from anton.core.backends.appcontainer import KillOnCloseJob

    # The parent starts its child only once it is in the job, so the child joins it too.
    parent_code = (
        "import subprocess, sys; sys.stdin.readline(); "
        f"print(subprocess.Popen([sys.executable, '-c', {_SLEEPER!r}], stdout=subprocess.DEVNULL).pid, flush=True)"
    )
    job = KillOnCloseJob()
    parent = subprocess.Popen(
        [sys.executable, "-c", parent_code], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
    )
    grandchild = None
    try:
        job.add(pid=parent.pid)
        parent.stdin.write("\n")
        parent.stdin.flush()
        grandchild = psutil.Process(int(parent.stdout.readline()))
        assert parent.wait(timeout=10) == 0
        assert grandchild.is_running()

        assert job.stop(timeout=3) is True

        grandchild.wait(timeout=3)
        assert not grandchild.is_running()
    finally:
        job.close()
        parent.kill()
        parent.wait(timeout=10)
        _stop(grandchild)


@windows
async def test_a_worktree_owner_drains_what_a_backend_started_after_its_launcher_exited():
    """The owner's own path with no sandbox: the backend joins the owner's job,
    and the drain ends what it started though the backend itself exited."""
    from anton.core.artifacts.backend_launcher import WorktreeBackendOwner

    owner = WorktreeBackendOwner()
    child = None
    try:
        launcher = await owner.spawn(
            sys.executable, "-c",
            "import subprocess, sys; "
            f"print(subprocess.Popen([sys.executable, '-c', {_SLEEPER!r}], stdout=subprocess.DEVNULL).pid, "
            "flush=True)",
            stdout=asyncio.subprocess.PIPE,
            env={key: value for key, value in os.environ.items() if key.upper() == "SYSTEMROOT"},
        )
        output, _ = await launcher.communicate()
        child = psutil.Process(int(output))
        assert child.is_running()

        await owner.close()

        child.wait(timeout=3)
        assert not child.is_running()
    finally:
        await owner.close()
        _stop(child)
