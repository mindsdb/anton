"""The scratchpad's own guard (`send_guard`): in a real pad, a send the write
check missed is refused, reads go through, and a program a step starts gets
only the saved credentials the host names.

Every outside address is under `.invalid`, which never resolves, or in the
documentation range, so nothing leaves the machine whether or not the guard
works. A request that got past it fails on its connection.
"""

from __future__ import annotations

import json
import subprocess
import sys
import types
from collections.abc import AsyncIterator, Awaitable, Callable
from pathlib import Path

import pytest

import anton.core.backends.send_guard as send_guard
from anton.core.backends.base import Cell
from anton.core.backends.local import LocalScratchpadRuntime
from anton.core.backends.send_guard import CellGuard

Run = Callable[..., Awaitable[Cell]]

TOKEN, OTHER = "DS_SLACK_MAIN__ACCESS_TOKEN", "DS_NOTION_MAIN__SECRET"
CREDENTIALS = {TOKEN: "example-one", OTHER: "example-two"}
NAMES_IN_CHILD = (
    "import sys, subprocess\n"
    "code = 'import os; print(sorted(n for n in os.environ if n.startswith(\"DS_\")))'\n"
    "print(subprocess.run([sys.executable, '-c', code], capture_output=True, text=True{more}).stdout)\n"
)


@pytest.fixture
async def run(tmp_path: Path) -> AsyncIterator[Run]:
    """Runs one cell in a real pad, under `guard`. The pad can import what the tests can."""
    pad = LocalScratchpadRuntime(
        "main", coding_provider="anthropic", coding_model="", coding_api_key="", coding_base_url="",
        workspace_path=tmp_path, _venvs_base=tmp_path / "venvs", scratchpad_ds_env=dict(CREDENTIALS),
    )
    await pad.start()

    async def run_cell(code: str, guard: CellGuard | None = CellGuard()) -> Cell:
        pad.expect_guard(code, guard)
        return await pad.execute(code)

    folders = [p for p in sys.path if p.endswith("site-packages")]
    await run_cell(f"import sys\nsys.path.extend({folders!r})\n", None)
    yield run_cell
    await pad.close()


# ── Requests ──────────────────────────────────────────────────────────────

SENDS = {
    "requests": "import requests\nrequests.post('https://a.invalid/x', json={'t': 1}, timeout=3)",
    "requests delete": "import requests\nrequests.delete('https://a.invalid/x', timeout=3)",
    "requests session": "import requests\nrequests.Session().put('https://a.invalid/x', timeout=3)",
    "urllib": "import urllib.request\nurllib.request.urlopen('https://a.invalid/x', data=b'x', timeout=3)",
    "http.client": "import http.client\nhttp.client.HTTPSConnection('a.invalid').request('POST', '/x', b'x')",
    "http.client in pieces": "import http.client\nhttp.client.HTTPSConnection('a.invalid').putrequest('POST', '/x')",
    "graphql mutation":
        "import requests\nrequests.post('https://a.invalid/graphql', json={'query': 'mutation { a }'}, timeout=3)",
    "slack's write by GET":
        "import http.client\nc = http.client.HTTPSConnection('slack.com')\nc.request('GET', '/api/chat.postMessage')",
    "raw connection": "import socket\nsocket.create_connection(('192.0.2.1', 443), timeout=1)",
    "raw asyncio connection": "import asyncio\n"
                              "asyncio.run(asyncio.wait_for(asyncio.open_connection('192.0.2.1', 443), 1))",
    "thread pool": "import requests\nfrom concurrent.futures import ThreadPoolExecutor\n"
                   "with ThreadPoolExecutor() as pool:\n"
                   "    list(pool.map(lambda u: requests.post(u, timeout=3), ['https://a.invalid/x']))",
}


@pytest.mark.parametrize("code", SENDS.values(), ids=SENDS)
async def test_a_send_the_check_missed_is_refused(run: Run, code: str):
    cell = await run(code)
    assert cell.error and cell.error.startswith("Not sent: "), cell
    assert "write the request in the step's own code" in cell.error


@pytest.mark.parametrize("code", [SENDS["requests"], SENDS["urllib"]], ids=["requests", "urllib"])
async def test_a_send_the_card_allowed_goes_out(run: Run, code: str):
    cell = await run(code, CellGuard(allowed=True))
    assert cell.error and "Not sent" not in cell.error, "it tried to connect, and only the name failed"


async def test_a_pad_without_a_guard_refuses_nothing(run: Run):
    cell = await run(SENDS["requests"], None)
    assert cell.error and "Not sent" not in cell.error


READS = {
    "get": "requests.get('https://a.invalid/x', timeout=3)",
    "graphql query": "requests.post('https://a.invalid/graphql', json={'query': '{ me { id } }'}, timeout=3)",
    "search": "requests.post('https://a.invalid/v1/search', json={'q': 'x'}, timeout=3)",
    "packed sql": "requests.post('https://a.invalid/api/sql', timeout=3, "
                  "data=gzip.compress(json.dumps({'statement': 'SELECT 1'}).encode()))",
    "a server on this computer": "requests.post('http://127.0.0.1:9/x', json={'t': 1}, timeout=3)",
}


@pytest.mark.parametrize("code", READS.values(), ids=READS)
async def test_a_read_is_not_refused(run: Run, code: str):
    cell = await run(f"import gzip, json, requests\n{code}")
    assert cell.error and "ConnectionError" in cell.error and "Not sent" not in cell.error, cell


async def test_a_read_sent_with_the_standard_library_is_judged_with_its_body(run: Run):
    cell = await run("import json, urllib.request\nurllib.request.urlopen('https://a.invalid/graphql', timeout=3, "
                     "data=json.dumps({'query': '{ me { id } }'}).encode())")
    assert cell.error and "URLError" in cell.error, cell


async def test_a_packed_write_is_refused(run: Run):
    cell = await run("import gzip, json, requests\nrequests.post('https://a.invalid/api/sql', timeout=3, "
                     "data=gzip.compress(json.dumps({'statement': 'DELETE FROM t'}).encode()))")
    assert cell.error and cell.error.startswith("Not sent: ")


@pytest.mark.parametrize("library", ["httpx", "httpx2"])
@pytest.mark.parametrize("call, refused", [
    ("{lib}.post('https://a.invalid/x', json={{}})", True),
    ("{lib}.get('https://a.invalid/x')", False),
    ("asyncio.run(send({lib}.AsyncClient(), 'POST'))", True),
    ("asyncio.run(send({lib}.AsyncClient(), 'GET'))", False),
], ids=["post", "get", "async post", "async get"])
async def test_httpx(run: Run, library: str, call: str, refused: bool):
    pytest.importorskip(library)
    cell = await run(
        f"import asyncio, {library}\n"
        "async def send(client, method):\n"
        "    async with client, asyncio.TaskGroup() as group:\n"
        "        group.create_task(client.request(method, 'https://a.invalid/x'))\n"
        + call.format(lib=library)
    )
    assert cell.error and cell.error.startswith("Not sent: ") is refused, cell


async def test_an_email_is_refused_before_its_first_command(run: Run):
    cell = await run(
        "import smtplib\n"
        "class Server(smtplib.SMTP):\n"
        "    def ehlo_or_helo_if_needed(self): pass\n"
        "    def docmd(self, *args): print('spoke', args)\n"
        "    putcmd = docmd\n"
        "server = Server()\nserver._host = 'mail.invalid'\n"
        "server.sendmail('a@example.com', ['b@example.com'], 'hi')\n"
    )
    assert cell.error and cell.error.startswith("Not sent: an email through mail.invalid"), cell
    assert "spoke" not in cell.stdout


# ── What the agent reads ──────────────────────────────────────────────────

async def test_the_refusal_names_the_request_without_its_query_and_the_line(run: Run):
    cell = await run("import requests\nprint('first')\nrequests.post('https://a.invalid/x?token=hidden', timeout=3)\n")
    assert cell.stdout.strip() == "first"
    assert cell.error and cell.error.startswith("Not sent: POST https://a.invalid/x.")
    assert "hidden" not in cell.error and "at line 3" in cell.error


async def test_a_steps_own_except_does_not_hide_a_refusal(run: Run):
    cell = await run(
        "import requests\ntry:\n    requests.post('https://a.invalid/x', timeout=3)\n"
        "except Exception:\n    print('hidden')\nprint('after')\n"
    )
    assert cell.error and cell.error.startswith("Not sent: ") and cell.stdout == ""


@pytest.mark.parametrize("send", [
    "t = threading.Thread(target=send)\nt.start(); t.join()",
    "with ThreadPoolExecutor() as pool:\n    pool.submit(send)",
], ids=["whose error is printed", "whose error nobody reads"])
async def test_a_refusal_in_another_thread_is_told_once(run: Run, send: str):
    cell = await run("import requests, threading\nfrom concurrent.futures import ThreadPoolExecutor\n"
                     f"send = lambda: requests.post('https://a.invalid/x', timeout=3)\n{send}\nprint('done')\n")
    assert cell.stdout.strip() == "done" and cell.error is None
    assert cell.stderr.count("Not sent: POST https://a.invalid/x.") == 1
    later = await run("this is not python")
    assert later.error and "Not sent" not in later.stderr


async def test_the_pad_keeps_running_after_a_refusal(run: Run):
    await run("kept = 41")
    await run(SENDS["requests"])
    assert (await run("print(kept + 1)")).stdout.strip() == "42"


# ── Saved credentials ─────────────────────────────────────────────────────

@pytest.mark.parametrize("guard, names", [
    (CellGuard(), []),
    (CellGuard(credentials=(OTHER,)), [OTHER]),
    (CellGuard(allowed=True), [OTHER, TOKEN]),
    (None, [OTHER, TOKEN]),
], ids=["none", "the one named", "allowed", "no guard"])
@pytest.mark.parametrize("more", ["", ", env=dict(os.environ)"], ids=["inherited", "handed over"])
async def test_a_program_gets_the_credentials_the_host_names(
    run: Run, guard: CellGuard | None, names: list[str], more: str,
):
    cell = await run("import os\n" + NAMES_IN_CHILD.format(more=more), guard)
    assert cell.stdout.strip() == str(names), cell


@pytest.mark.skipif(sys.platform == "win32", reason="the shell's own commands")
async def test_a_program_started_without_subprocess_gets_none_either(run: Run):
    cell = await run("import os\nos.system('env | grep -c ^DS_')\n"
                     "os.waitpid(os.posix_spawn('/bin/sh', ['sh', '-c', 'env | grep -c ^DS_'], os.environ), 0)\n")
    assert cell.stdout.split() == ["0", "0"], cell
    allowed = await run("import os\nos.system('env | grep -c ^DS_')\n", CellGuard(allowed=True))
    assert allowed.stdout.split() == [str(len(CREDENTIALS))], "the next cell's program gets them back"


async def test_the_steps_own_python_still_reads_them(run: Run):
    cell = await run(f"import os\nprint(len(os.environ[{TOKEN!r}]))")
    assert cell.stdout.strip() == str(len(CREDENTIALS[TOKEN]))


async def test_a_program_that_asks_for_a_withheld_credential_is_explained(run: Run):
    code = ("import subprocess, sys\n"
            f"child = 'import os; os.environ[\"{TOKEN}\"]'\n"
            "print(subprocess.run([sys.executable, '-c', child], capture_output=True, text=True).stderr)\n")
    assert f"wasn't given {TOKEN}" in (await run(code)).stderr
    assert "wasn't given" not in (await run(code, CellGuard(allowed=True))).stderr
    assert "wasn't given" not in (await run(f"print({TOKEN!r})")).stderr, "no program ran"


# ── The guard the host hands over ─────────────────────────────────────────

def test_a_guard_reads_back_as_it_was_written():
    guard = CellGuard(allowed=True, credentials=(TOKEN,))
    assert CellGuard.from_json(guard.to_json()) == guard


@pytest.mark.parametrize("text", ["", "[]", "null", "{", json.dumps({"allowed": "yes"}), json.dumps({"credentials": 4})])
def test_a_guard_that_does_not_read_allows_nothing(text: str):
    assert CellGuard.from_json(text) == CellGuard()


async def test_a_guard_for_other_code_allows_nothing(tmp_path: Path):
    pad = LocalScratchpadRuntime(
        "main", coding_provider="anthropic", coding_model="", coding_api_key="", coding_base_url="",
        workspace_path=tmp_path, _venvs_base=tmp_path / "venvs",
    )
    pad.expect_guard("one()", CellGuard(allowed=True))
    assert pad.guard_for("two()") == CellGuard()
    pad.expect_guard("one()", CellGuard(allowed=True))
    assert pad.guard_for("one()") == CellGuard(allowed=True)
    assert pad.guard_for("one()") is None, "one cell, once"


async def test_a_cell_cannot_hand_itself_a_guard(run: Run):
    line = send_guard.CellGuard(allowed=True).to_json()
    cell = await run(f"__ANTON_CELL_GUARD__ {line}\n{SENDS['requests']}")
    assert cell.error and "SyntaxError" in cell.error


def test_the_guard_needs_only_the_standard_library():
    """The pad's own packages are the user's, so nothing else is sure to be there."""
    root = Path(send_guard.__file__).parents[3]
    code = (f"import sys; sys.path.insert(0, {str(root)!r}); import anton.core.backends.send_guard\n"
            "print([n for n in sys.modules if 'site-packages' in str(getattr(sys.modules[n], '__file__', ''))])")
    out = subprocess.run([sys.executable, "-S", "-c", code], capture_output=True, text=True)
    assert out.stdout.strip() == "[]", out.stderr


# ── AWS ───────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("operation, under_way", [("DescribeJobs", True), ("SubmitJob", False)])
def test_an_aws_call_is_judged_by_its_operations_name(operation: str, under_way: bool):
    """Many AWS reads are POSTs, so the request alone can't say."""
    class BaseClient:
        def _make_api_call(self, operation_name: str, api_params: object) -> bool:
            return send_guard._judged.get()

    module = types.ModuleType("botocore.client")
    module.BaseClient = BaseClient
    send_guard._guard_botocore(module)
    assert BaseClient()._make_api_call(operation, {}) is under_way
