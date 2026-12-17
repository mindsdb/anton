"""The pad's stderr pipe, against a program a cell starts that writes a lot to it."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from anton.core.backends.local import LocalScratchpadRuntime

pytestmark = [pytest.mark.slow]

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
