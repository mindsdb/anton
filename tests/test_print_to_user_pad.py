"""print_to_user() in real cells of a local scratchpad."""
from __future__ import annotations

import asyncio
import sys
from functools import partial
from types import SimpleNamespace

import pytest

from anton.chat_session import get_runtime_factory
from anton.core.backends.base import Cell
from anton.core.backends.local import LocalScratchpadRuntime
from anton.core.backends.manager import ScratchpadManager
from anton.core.backends.remote import remote_scratchpad_runtime_factory
from anton.core.backends.user_text import UserText
from anton.core.backends.wire import USER_TEXT_MAX

_DEFAULTS = dict(coding_provider="anthropic", coding_model="", coding_api_key="", coding_base_url="")


@pytest.fixture
async def pad(monkeypatch):
    # A fast beat, so a cell that is killed has sent what it printed.
    monkeypatch.setenv("ANTON_SCRATCHPAD_HEARTBEAT_INTERVAL", "0.2")
    runtime = LocalScratchpadRuntime(name="print-to-user", **_DEFAULTS)
    await runtime.start()
    try:
        yield runtime
    finally:
        await runtime.close()


async def _run(pad, code: str, **kwargs) -> tuple[list[UserText], Cell]:
    items = [item async for item in pad.execute_streaming(code, **kwargs)]
    return [item for item in items if isinstance(item, UserText)], items[-1]


async def test_each_call_comes_as_its_own_text(pad):
    shown, cell = await _run(
        pad, "print_to_user('tree')\nprint_to_user('| a |', format='md')\nprint('done')", user_text=True
    )
    assert [(item.text, item.format) for item in shown] == [("tree", "text"), ("| a |", "md")]
    assert cell.stdout == "done\n"


async def test_other_values(pad):
    shown, cell = await _run(pad, "print_to_user('')\nprint_to_user(' \\n')\nprint_to_user(42)", user_text=True)
    assert [item.text for item in shown] == ["42"]
    assert cell.error is None
    _, cell = await _run(pad, "print_to_user('x', format='html')", user_text=True)
    assert "ValueError: format must be one of 'text', 'md', not 'html'" in cell.error


async def test_without_permission_the_text_is_printed_with_a_note(pad):
    shown, cell = await _run(pad, "print_to_user('tree')")
    assert shown == []
    assert cell.stdout.startswith("[print_to_user] The user can't see this")
    assert cell.stdout.endswith("tree\n")


async def test_the_permission_is_for_one_cell(pad):
    await _run(pad, "x = 1", user_text=True)
    shown, cell = await _run(pad, "print_to_user('tree')")
    assert shown == [] and "tree" in cell.stdout


async def test_a_long_text_is_cut_to_the_limit(pad):
    shown, _ = await _run(pad, "print_to_user('a' * 120_000)\nprint_to_user('b')", user_text=True)
    assert len(shown[0].text) == USER_TEXT_MAX and shown[0].total == 120_000
    assert shown[1].text == "" and shown[1].cut


async def test_a_text_past_the_wires_line_limit_is_cut_in_the_pad(pad):
    shown, cell = await _run(pad, "print_to_user('a' * 20_000_000)", user_text=True)
    assert shown[0].total == 20_000_000 and cell.error is None


async def test_a_loop_past_the_limit_keeps_the_cell_running(pad):
    shown, cell = await _run(pad, "for _ in range(200):\n    print_to_user('a' * 1_000)", user_text=True)
    assert USER_TEXT_MAX - 200 < sum(len(item.text) for item in shown) <= USER_TEXT_MAX and cell.error is None


async def test_text_sent_before_an_error_or_a_crash_is_kept(pad):
    shown, cell = await _run(pad, "print_to_user('before')\n1 / 0", user_text=True)
    assert [item.text for item in shown] == ["before"] and "ZeroDivisionError" in cell.error
    shown, cell = await _run(pad, "import os\nprint_to_user('before')\nos._exit(3)", user_text=True)
    assert [item.text for item in shown] == ["before"] and cell.ended_process


async def test_text_sent_before_a_timeout_is_kept(pad, monkeypatch):
    monkeypatch.setattr("anton.core.backends.local.compute_timeouts", lambda _seconds: (2.0, 2.0))
    shown, cell = await _run(pad, "import time\nprint_to_user('before')\ntime.sleep(30)", user_text=True)
    assert [item.text for item in shown] == ["before"] and "timed out" in cell.error


async def test_a_thread_of_an_earlier_cell(pad, tmp_path):
    """Its call counts for the cell that runs then, and shows nothing between cells."""
    release, sent = tmp_path / "release", tmp_path / "sent"
    start = (
        "import os, threading, time\ngo = threading.Event()\n"
        "def work():\n"
        "    deadline = time.monotonic() + 10\n"
        f"    while not os.path.exists({str(release)!r}) and time.monotonic() < deadline:\n"
        "        time.sleep(0.02)\n"
        "    print_to_user('between')\n"
        f"    open({str(sent)!r}, 'w').close()\n"
        "    go.wait(10)\n"
        "    print_to_user('from thread')\n"
        "thread = threading.Thread(target=work, daemon=True)\nthread.start()"
    )
    shown, _ = await _run(pad, start, user_text=True)
    assert shown == []
    release.touch()

    async def wait_until_sent() -> None:
        while not sent.exists():
            await asyncio.sleep(0.02)

    await asyncio.wait_for(wait_until_sent(), 10)
    shown, _ = await _run(pad, "go.set()\nthread.join(10)", user_text=True)
    assert [item.text for item in shown] == ["from thread"]


@pytest.mark.skipif(sys.platform == "win32", reason="no fork on Windows")
async def test_a_forked_child_gets_an_error_the_agent_can_read(pad):
    code = (
        "import multiprocessing as mp\nctx = mp.get_context('fork')\n"
        "p = ctx.Process(target=print_to_user, args=('x',)); p.start(); p.join()\n"
    )
    shown, cell = await _run(pad, code, user_text=True)
    assert shown == [] and "works only in the cell's own process" in cell.stderr
    pool = "with ctx.Pool(1) as pool:\n    pool.map(print_to_user, ['x'])"
    shown, cell = await _run(pad, pool, user_text=True)
    assert shown == [] and "works only in the cell's own process" in cell.error


async def test_an_agents_own_value_under_the_name_stays(pad):
    await _run(pad, "print_to_user = 5", user_text=True)
    _, cell = await _run(pad, "print(print_to_user)", user_text=True)
    assert cell.stdout == "5\n"


def test_only_the_local_runtime_shows_text():
    def shows(factory) -> bool:
        return ScratchpadManager(runtime_factory=factory, **_DEFAULTS).pads_show_user_text

    assert shows(get_runtime_factory(SimpleNamespace(backend="local")))
    assert not shows(partial(remote_scratchpad_runtime_factory, endpoint_url="https://x", api_key="k"))
