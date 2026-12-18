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


@posix_only
async def test_output_that_ends_inside_a_character_shows_that_it_was_cut(tmp_path: Path):
    (cell,) = await _run(tmp_path, "import os\nos.write(1, b'caf\\xc3')\n")
    assert cell.stdout == "caf\ufffd"


@posix_only
async def test_a_cells_prints_and_its_programs_output_keep_their_order(tmp_path: Path):
    (cell,) = await _run(
        tmp_path, "import os\nfor i in range(300):\n    print('cell', i)\n    os.write(1, b'program %d\\n' % i)\n")
    assert cell.stdout == "".join(f"cell {i}\nprogram {i}\n" for i in range(300))


@posix_only
async def test_a_forked_child_that_prints_takes_none_of_the_cells_output(tmp_path: Path):
    (cell,) = await _run(tmp_path, (
        "import os, signal, time\npid = os.fork()\n"
        "if pid == 0:\n    while True:\n        print('in the child')\n"
        "for i in range(300):\n    time.sleep(0.001)\n    os.write(1, b'line %d\\n' % i)\n"
        "os.kill(pid, signal.SIGKILL)\nos.waitpid(pid, 0)\n"
    ))
    assert cell.error is None
    assert cell.stdout == "".join(f"line {i}\n" for i in range(300))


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
async def test_a_program_left_running_prints_into_no_later_cell(tmp_path: Path):
    child = "import time\nfor i in range(40):\n    print('tick', i, flush=True)\n    time.sleep(0.1)\n"
    started, after, later = await _run(
        tmp_path,
        f"import subprocess, sys, time\nchild = subprocess.Popen([sys.executable, '-c', {child!r}])\ntime.sleep(1)\n",
        "import time\ntime.sleep(1)\nprint('next')",
        "print(child.wait(timeout=30))",
    )
    assert "tick 0" in started.stdout
    assert after.stdout == "next\n" and after.stderr == ""
    assert later.stdout == "0\n"


async def test_a_long_stderr_comes_back_as_its_end(tmp_path: Path):
    lines, one_line = await _run(
        tmp_path,
        "import sys\nsys.stderr.write('first\\n' + 'warning: x\\n' * 30_000 + 'last')\n",
        "import sys\nsys.stderr.write('x' * 300_000)\n",
    )
    assert lines.error is None and one_line.error is None
    assert lines.stderr.startswith("(stderr cut to its last ") and "of 330,010 characters)" in lines.stderr
    assert lines.stderr.endswith("warning: x\nlast") and "first" not in lines.stderr
    assert len(lines.stderr) < 11_000
    # With no line to cut at, none of it is safe to show.
    assert one_line.stderr == (
        "... (stderr withheld: its last characters hold too few line breaks to scrub safely, "
        "as with very long lines; 300000 chars total)"
    )
