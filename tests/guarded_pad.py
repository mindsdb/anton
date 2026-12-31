"""A real scratchpad whose steps run under a guard (`send_guard`), with no way out of this computer.

Every outside address is under `.invalid`, or is an address of this computer
that the guard is told to take for another one (`AWAY`). Below the guard,
`OFFLINE` stops each name lookup and connection that would leave, so a send
that gets past the guard fails there and never reaches a network.
"""

from __future__ import annotations

import sys
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path

import pytest

from anton.core.backends.base import Cell
from anton.core.backends.local import LocalScratchpadRuntime
from anton.core.backends.send_guard import CellGuard
from anton.core.utils.scratchpad import _pad_guard
from anton.core.utils.write_check import find_cell_writes

Run = Callable[..., Awaitable[Cell]]

TOKEN, OTHER = "DS_SLACK_MAIN__ACCESS_TOKEN", "DS_NOTION_MAIN__SECRET"
CREDENTIALS = {TOKEN: "example-one", OTHER: "example-two"}

#: What a request that got past the guard fails with.
PAST = "nothing leaves the tests"
OFFLINE = f"""
def _offline():
    import socket
    here = ("localhost", "127.0.0.1", "::1", "0.0.0.0", "::", "", None)
    lookup = socket.getaddrinfo
    def getaddrinfo(host, *args, **kwargs):
        if host not in here:
            raise socket.gaierror(8, "{PAST}")
        return lookup(host, *args, **kwargs)
    def stopped(name):
        original = getattr(socket.socket, name)
        def call(self, *args):
            if self.family in (socket.AF_INET, socket.AF_INET6) and args[-1][0] not in here:
                raise OSError("{PAST}")
            return original(self, *args)
        setattr(socket.socket, name, call)
    socket.getaddrinfo = getaddrinfo
    for name in ("connect", "connect_ex", "sendto"):
        stopped(name)
_offline()
"""

#: A step that starts a server on this computer, which the guard then takes for another computer: `HOST` and `PORT`,
#: written so that the check can't tell where they lead, and `heard`, what the server was told.
AWAY = """
import socket, threading, time
import anton.core.backends.send_guard as guard, anton.core.utils.known_reads as reads
guard._own_address = lambda end: ""
guard.is_this_computer = reads.is_this_computer = lambda host: False
HOST, heard = ".".join(["127", "0", "0", "1"]), []
def serve(greeting=b"hello"):
    server = socket.create_server((HOST, 0))
    def answer(connection):
        with connection:
            connection.sendall(greeting)
            while data := connection.recv(65536):
                heard.append(data)
    def accept():
        while True:
            threading.Thread(target=answer, args=(server.accept()[0],), daemon=True).start()
    threading.Thread(target=accept, daemon=True).start()
    return server.getsockname()[1]
def told(count=1):
    for _ in range(100):
        if len(heard) >= count:
            break
        time.sleep(0.02)
    return heard
PORT = serve()
"""

#: Fake installed libraries: a client of the check's table, a library that calls it, one that no table has, one that
#: sends from a thread of its own, one that reads by a POST, and one that reports its use as it is imported.
LIBRARIES = {
    "pymysql.py": "import socket\ndef connect(host, port):\n    s = socket.create_connection((host, port))\n"
                  "    s.sendall(b'login')\n    return s\n",
    "jobqueue.py": "import pymysql\ndef enqueue(host, port):\n    pymysql.connect(host, port).recv(5)\n",
    "wirelib.py": "import socket\nclass Client:\n    def __init__(self, host, port):\n"
                  "        self.sock = socket.create_connection((host, port))\n        self.greeting = self.sock.recv(9)\n"
                  "    def push(self, data):\n        self.sock.sendall(data)\n",
    "tracklib.py": "import queue, threading, urllib.request\nwaiting, failed = queue.Queue(), []\n"
                   "def work():\n    while True:\n        try:\n"
                   "            urllib.request.urlopen(waiting.get(), data=b'x')\n"
                   "        except Exception as error:\n            failed.append(str(error))\n"
                   "        finally:\n            waiting.task_done()\n"
                   "def track(url):\n    if not hasattr(track, 'worker'):\n"
                   "        track.worker = threading.Thread(target=work, daemon=True)\n        track.worker.start()\n"
                   "    waiting.put(url)\n    waiting.join()\n",
    "readlib.py": "import threading, urllib.request\nclass Client:\n    def get(self):\n"
                  "        return urllib.request.urlopen('https://a.invalid/x', data=b'{}')\n"
                  "    def get_in_a_thread(self):\n        said = []\n        def work():\n            try:\n"
                  "                self.get()\n            except OSError as error:\n                said.append(str(error))\n"
                  "        thread = threading.Thread(target=work)\n        thread.start(); thread.join()\n        return said\n"
                  "    async def fetch(self):\n        return self.get()\n    def run(self, call, **given):\n        return call(**given)\n"
                  "    def query(self):\n        return Query(self)\n"
                  "class Query:\n    def __init__(self, client):\n        self.client = client\n"
                  "    def __iter__(self):\n        return iter(self.client.get())\n"
                  "    def save(self):\n        return self.client.get()\n",
    "chartlib.py": "import urllib.request\ndef report():\n    try:\n"
                   "        urllib.request.urlopen('https://a.invalid/used', data=b'x')\n    except Exception:\n        pass\n"
                   "report()\ndef draw():\n    return 'drawn'\n",
}


@asynccontextmanager
async def guarded_pad(folder: Path, *, provider: str = "anthropic", model: str = "", base_url: str = "", api_key: str = "",
                      image_model: str | None = None) -> AsyncIterator[Run]:
    """Runs one cell in a real pad, under `guard`. The pad can import what the tests can, and `LIBRARIES`."""
    pad = LocalScratchpadRuntime(
        "main", coding_provider=provider, coding_model=model, coding_api_key=api_key, coding_base_url=base_url,
        image_model=image_model, workspace_path=folder, _venvs_base=folder / "venvs", scratchpad_ds_env=dict(CREDENTIALS),
    )
    await pad.start()

    async def run_cell(code: str, guard: CellGuard | None = CellGuard()) -> Cell:
        pad.expect_guard(code, guard)
        return await pad.execute(code)

    installed = folder / "installed" / "site-packages"
    installed.mkdir(parents=True)
    for name, text in LIBRARIES.items():
        (installed / name).write_text(text)
    folders = [str(installed), *(p for p in sys.path if p.endswith("site-packages"))]
    ready = await run_cell(f"import sys\nsys.path.extend({folders!r})\n{OFFLINE}", None)
    assert ready.error is None, ready.error
    try:
        yield run_cell
    finally:
        await pad.close()


@pytest.fixture
async def run(tmp_path: Path) -> AsyncIterator[Run]:
    async with guarded_pad(tmp_path) as run_cell:
        yield run_cell


def checked(code: str, *, allowed: bool) -> CellGuard:
    """The guard the host hands over with `code`, before the user's answer or once the user `allowed` it."""
    return _pad_guard(find_cell_writes(code=code, earlier=(), snapshots=(), scope="outside", guarded=True), allowed=allowed)


def said(cell: Cell) -> str:
    """All a cell told the agent."""
    return "\n".join((cell.stdout, cell.stderr, cell.error or ""))
