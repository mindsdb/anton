"""What a program a cell starts with no capture prints, and the pad's stderr pipe."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import pytest

from anton.core.backends.local import LocalScratchpadRuntime

pytestmark = [pytest.mark.slow]

posix_only = pytest.mark.skipif(sys.platform == "win32", reason="the pad captures its descriptors on POSIX only")


def _pad(tmp_path: Path) -> LocalScratchpadRuntime:
    return LocalScratchpadRuntime(
        "main", coding_provider="anthropic", coding_model="", coding_api_key="", coding_base_url="",
        workspace_path=tmp_path, _venvs_base=tmp_path / "venvs",
    )


async def _run(tmp_path: Path, *cells: str):
    pad = _pad(tmp_path)
    await pad.start()
    try:
        return [await asyncio.wait_for(pad.execute(code), timeout=90) for code in cells]
    finally:
        await pad.close()


@posix_only
async def test_a_childs_stdout_and_stderr_are_the_cells_output(tmp_path: Path):
    child = "import sys; print('from child'); print('child warning', file=sys.stderr)"
    (cell,) = await _run(
        tmp_path,
        f"import subprocess, sys\nprint('before')\nsubprocess.run([sys.executable, '-c', {child!r}])\nprint('after')\n",
    )
    assert cell.error is None, cell
    assert {"before", "from child", "after"} <= set(cell.stdout.split("\n"))
    assert "child warning" in cell.stderr
    assert "child warning" not in cell.stdout


@posix_only
async def test_a_shell_command_run_with_os_system_shows_its_output(tmp_path: Path):
    (cell,) = await _run(tmp_path, "import os\nos.system('echo shell says hi')\n")
    assert "shell says hi" in cell.stdout


@posix_only
async def test_bytes_written_to_the_descriptors_keep_split_characters_whole(tmp_path: Path):
    (cell,) = await _run(tmp_path, "import os\nos.write(1, 'caf\\u00e9 '.encode() * 40000)\n")
    assert cell.error is None and "�" not in cell.stdout


async def test_a_child_that_floods_stderr_does_not_block_the_cell(tmp_path: Path):
    child = "import sys; sys.stderr.write('x' * 2_000_000); print('child done')"
    flood, after = await _run(
        tmp_path,
        "import subprocess, sys\n"
        f"print(subprocess.run([sys.executable, '-c', {child!r}], stdout=subprocess.PIPE, text=True).stdout)\n",
        "print('next')",
    )
    assert flood.error is None and "child done" in flood.stdout, flood
    assert after.stdout.strip() == "next"


@posix_only
async def test_output_a_child_left_running_prints_later_is_not_a_later_cells_result(tmp_path: Path):
    child = "import time\nfor i in range(40):\n    print('tick', i, flush=True)\n    time.sleep(0.1)\n"
    started, after = await _run(
        tmp_path,
        f"import subprocess, sys\nchild = subprocess.Popen([sys.executable, '-c', {child!r}])\n",
        "print('next')",
    )
    assert started.error is None and after.error is None
    assert "next" in after.stdout.split("\n")
