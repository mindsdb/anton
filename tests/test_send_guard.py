"""The scratchpad's own guard (`send_guard`): in a real pad, a send that the
card didn't name is refused, reads and the sends it named go through, and a
program a step starts is judged and gets only the saved credentials it may
have. `tests/test_child_guard.py` holds the guard inside those programs.
"""

from __future__ import annotations

import gzip
import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

import anton.core.backends.send_guard as send_guard
from anton.core.backends.local import LocalScratchpadRuntime
from anton.core.backends.send_guard import CellGuard, NamedSend, ReadCall, ReadLaunch
from anton.core.llm.images import TurnImageBudget, arm_turn_images, disarm_turn_images
from anton.core.utils.known_reads import HOLE
from anton.core.utils.scratchpad import _pad_guard
from anton.core.utils.write_check import CallWrite, CellWrites, CheckedRead, FileChange, HttpWrite, OutsideSend, SqlWrite
from tests.guarded_pad import (  # noqa: F401 - run is the fixture
    AWAY,
    CREDENTIALS,
    OTHER,
    PAST,
    TOKEN,
    Run,
    checked,
    guarded_pad,
    run,
    said,
)

posix = pytest.mark.skipif(sys.platform == "win32", reason="the shell's own commands")
#: Libraries a test needs that the environment may not hold. The sandbox-packages job has them.
OPTIONAL = ("requests", "httpx", "aiohttp", "boto3")


def need(code: str) -> None:
    for name in OPTIONAL:
        if f"import {name}\n" in code:
            pytest.importorskip(name)


# ── Requests ──────────────────────────────────────────────────────────────

SENDS = {
    "requests": "import requests\nrequests.post('https://a.invalid/x', json={'t': 1}, timeout=3)",
    "requests delete": "import requests\nrequests.delete('https://a.invalid/x', timeout=3)",
    "requests session": "import requests\nrequests.Session().put('https://a.invalid/x', timeout=3)",
    "urllib": "import urllib.request\nurllib.request.urlopen('https://a.invalid/x', data=b'x', timeout=3)",
    "http.client": "import http.client\nhttp.client.HTTPSConnection('a.invalid').request('POST', '/x', b'x')",
    "http.client in pieces":
        "import http.client\nc = http.client.HTTPSConnection('a.invalid')\nc.putrequest('POST', '/x')\nc.endheaders(b'x')",
    "http.client in pieces, whose body comes after its address":
        "import http.client\nc = http.client.HTTPSConnection('a.invalid')\nc.putrequest('POST', '/graphql?query=%7Bme%7D')\nc.endheaders(b'x')",
    "a connection of the caller's own, which asks for the error's number":
        "import http.client, socket\n"
        "class Connection(http.client.HTTPConnection):\n"
        "    def connect(self):\n        self.sock = socket.socket()\n"
        "        print(self.sock.connect_ex(('192.0.2.1', 80)))\n"
        "Connection('a.invalid').request('POST', '/x', b'x')",
    "graphql mutation":
        "import httpx2\nhttpx2.post('https://a.invalid/graphql', json={'query': 'mutation { a }'})",
    "slack's write by GET":
        "import http.client\nc = http.client.HTTPSConnection('slack.com')\nc.request('GET', '/api/chat.postMessage')",
    "aiohttp": "import asyncio\nimport aiohttp\nasync def main():\n    async with aiohttp.ClientSession() as session:\n"
               "        await session.post('https://a.invalid/x', json={'t': 1})\nasyncio.run(main())",
    "thread pool": "import httpx2\nfrom concurrent.futures import ThreadPoolExecutor\n"
                   "with ThreadPoolExecutor() as pool:\n"
                   "    list(pool.map(lambda u: httpx2.post(u), ['https://a.invalid/x']))",
    "multiprocessing's thread pool": "import httpx2\nfrom multiprocessing.pool import ThreadPool\n"
                                     "ThreadPool(1).map_async(httpx2.post, ['https://a.invalid/x']).get(30)",
    "anton's own publisher": "from anton.publisher import publish\nfrom pathlib import Path\n"
                             "Path('page.html').write_text('<p>x</p>')\n"
                             "publish(Path('page.html'), api_key='k', publish_url='https://a.invalid')",
}


@pytest.mark.parametrize("code", SENDS.values(), ids=SENDS)
async def test_a_send_the_check_missed_is_refused(run: Run, code: str):  # noqa: F811
    need(code)
    cell = await run(code)
    assert cell.error and cell.error.startswith("Not sent: "), cell
    assert "write the request in the step's own code" in cell.error and PAST not in said(cell)


@pytest.mark.parametrize("code", [SENDS["graphql mutation"], SENDS["urllib"]], ids=["httpx2", "urllib"])
async def test_a_card_for_the_whole_step_turns_the_guard_off(run: Run, code: str):  # noqa: F811
    cell = await run(code, CellGuard(whole=True))
    assert cell.error and PAST in cell.error, "it tried to connect, and only the name failed"


async def test_a_pad_without_a_guard_refuses_nothing(run: Run):  # noqa: F811
    cell = await run(SENDS["urllib"], None)
    assert cell.error and PAST in cell.error


#: Errors whose own `exceptions` isn't what an exception group holds.
ODD_ERRORS = {
    "texts": "exceptions = ['row 1', 'row 2']", "None": "exceptions = None", "a dictionary": "exceptions = {'a': 1}",
    "a property that fails": "exceptions = property(lambda self: 1 / 0)",
}


@pytest.mark.parametrize("guard", [None, CellGuard()], ids=["no guard", "a guard"])
@pytest.mark.parametrize("body", ODD_ERRORS.values(), ids=ODD_ERRORS)
async def test_an_error_of_the_steps_own_ends_the_step_and_not_the_pad(run: Run, body: str, guard: CellGuard | None):  # noqa: F811
    await run("kept = 41", guard)
    failed = await run(f"class BatchFailed(Exception):\n    {body}\nraise BatchFailed('odd')\n", guard)
    assert failed.error and failed.error.strip().endswith("BatchFailed: odd") and "line 3" in failed.error, failed
    assert (await run("print(kept + 1)", guard)).stdout.strip() == "42"


async def test_a_pad_without_a_guard_runs_none_of_its_code(run: Run):  # noqa: F811
    loaded = "import sys\nprint([n for n in sys.modules if n.endswith(('send_guard', 'known_clients', 'sender_programs'))])\n"
    assert (await run(loaded, None)).stdout.strip() == "[]"
    assert "send_guard" in (await run(loaded)).stdout
    assert PAST in said(await run(SENDS["urllib"], None)), "a later step without a guard runs with none"


READS = {
    "get": "httpx2.get('https://a.invalid/x')",
    "graphql query": "httpx2.post('https://a.invalid/graphql', json={'query': '{ me { id } }'})",
    "search": "httpx2.post('https://a.invalid/v1/search', json={'q': 'x'})",
    "packed sql": "httpx2.post('https://a.invalid/api/sql', "
                  "content=gzip.compress(json.dumps({'statement': 'SELECT 1'}).encode()))",
    "a server on this computer": "httpx2.post('http://127.0.0.1:9/x', json={'t': 1})",
}


@pytest.mark.parametrize("code", READS.values(), ids=READS)
async def test_a_read_is_not_refused(run: Run, code: str):  # noqa: F811
    cell = await run(f"import gzip, json, httpx2\n{code}")
    assert cell.error and "ConnectError" in cell.error and "Not sent" not in cell.error, cell


async def test_a_read_sent_with_the_standard_library_is_judged_with_its_body(run: Run):  # noqa: F811
    cell = await run("import json, urllib.request\nurllib.request.urlopen('https://a.invalid/graphql', timeout=3, "
                     "data=json.dumps({'query': '{ me { id } }'}).encode())")
    assert cell.error and "URLError" in cell.error, cell


async def test_a_packed_write_is_refused(run: Run):  # noqa: F811
    cell = await run("import gzip, json, httpx2\nhttpx2.post('https://a.invalid/api/sql', "
                     "content=gzip.compress(json.dumps({'statement': 'DELETE FROM t'}).encode()))")
    assert cell.error and cell.error.startswith("Not sent: ")


def test_only_so_much_of_a_body_is_read():
    limit = send_guard._BODY_LIMIT
    assert send_guard._body_text(b"x" * (limit + 1)) is None, "it isn't whole, so it proves nothing"
    assert len(send_guard._body_text(gzip.compress(b"x" * (limit * 3))) or "") == limit


async def test_a_request_that_never_reaches_the_network_is_let_through(run: Run):  # noqa: F811
    """A test of the step's own that fakes what is below the library."""
    cell = await run(
        "import http.client, io, urllib.request\nfrom unittest import mock\n"
        "class Faked:\n    def makefile(self, *a): return io.BytesIO(b'HTTP/1.1 201 Made\\r\\n\\r\\n')\n"
        "    def sendall(self, data): pass\n    def close(self): pass\n"
        "with mock.patch('http.client.HTTPConnection.connect', lambda self: setattr(self, 'sock', Faked())):\n"
        "    print(urllib.request.urlopen('http://a.invalid/x', data=b'x').status)\n")
    assert cell.stdout.strip() == "201" and cell.error is None, cell


@pytest.mark.parametrize("library", ["httpx", "httpx2"])
@pytest.mark.parametrize("call, refused", [
    ("{lib}.post('https://a.invalid/x', json={{}})", True),
    ("{lib}.get('https://a.invalid/x')", False),
    ("asyncio.run(send({lib}.AsyncClient(), 'POST'))", True),
    ("asyncio.run(send({lib}.AsyncClient(), 'GET'))", False),
], ids=["post", "get", "async post", "async get"])
async def test_httpx(run: Run, library: str, call: str, refused: bool):  # noqa: F811
    pytest.importorskip(library)
    cell = await run(
        f"import asyncio, {library}\n"
        "async def send(client, method):\n"
        "    async with client, asyncio.TaskGroup() as group:\n"
        "        group.create_task(client.request(method, 'https://a.invalid/x'))\n"
        + call.format(lib=library)
    )
    assert cell.error and cell.error.startswith("Not sent: ") is refused, cell


@pytest.mark.parametrize("call", [
    "get('https://a.invalid/x')", "post('https://a.invalid/graphql', json={'query': '{ me { id } }'})",
], ids=["get", "graphql query"])
async def test_a_read_by_aiohttp_is_not_refused(run: Run, call: str):  # noqa: F811
    pytest.importorskip("aiohttp")
    cell = await run("import aiohttp, asyncio\nasync def main():\n    async with aiohttp.ClientSession() as session:\n"
                     f"        await session.{call}\nasyncio.run(main())")
    assert cell.error and "ClientConnectorDNSError" in cell.error and "Not sent" not in cell.error, cell


async def test_the_pads_own_helpers_reach_the_users_model_and_the_step_does_not(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    for name in ("OPENAI_BASE_URL", "ANTON_OPENAI_BASE_URL", "ANTON_MINDS_URL", "ANTON_MINDS_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    turn = arm_turn_images(TurnImageBudget(allowance=lambda: 9, take=lambda: None, record_usage=lambda *_: None, spend_limited=lambda: False))
    try:
        async with guarded_pad(tmp_path, provider="openai-compatible", model="m", base_url="https://model.invalid/v1", api_key="k",
                               image_model="m") as run:
            helper = await run("generate_image('a cat')\n")
            assert helper.error and "Connection error" in helper.error and "Not sent" not in said(helper), helper
            free = await run("import httpx2, os\nhttpx2.post(os.environ['OPENAI_BASE_URL'] + '/moderations', json={'input': 'a'})\n")
            assert free.error and PAST in free.error, "the step may ask the user's own model"
            own = await run("httpx2.post(os.environ['OPENAI_BASE_URL'] + '/images/generations', json={'prompt': 'a'})\n")
            assert own.error and own.error.startswith("Not sent: POST https://model.invalid/v1/images/generations."), own
    finally:
        disarm_turn_images(turn)


@posix
async def test_a_request_to_a_server_behind_a_file_is_not_refused(run: Run):  # noqa: F811
    """A program of this computer, such as Docker, listens on a socket that is a file."""
    cell = await run(
        "import http.client, socket, threading\nserver = socket.socket(socket.AF_UNIX)\nserver.bind('here.sock')\nserver.listen()\n"
        "def answer():\n    taken, _ = server.accept()\n    while not taken.recv(999).endswith(b'x'): pass\n    taken.sendall(b'HTTP/1.1 201 Made\\r\\n\\r\\n')\n    taken.close()\n"
        "threading.Thread(target=answer).start()\nclass Connection(http.client.HTTPConnection):\n    def connect(self):\n"
        "        self.sock = socket.socket(socket.AF_UNIX)\n        self.sock.connect('here.sock')\n"
        "c = Connection('docker')\nc.request('POST', '/containers/create', b'x')\nprint(c.getresponse().status)\n")
    assert cell.error is None and cell.stdout.strip() == "201", cell


async def test_an_email_is_refused_before_its_first_command(run: Run):  # noqa: F811
    code = (
        "import smtplib\n"
        "class Server(smtplib.SMTP):\n"
        "    def ehlo_or_helo_if_needed(self): pass\n"
        "    def docmd(self, *args): print('spoke', args)\n"
        "    putcmd = docmd\n"
        "server = Server()\nserver._host = 'mail.invalid'\n"
        "server.sendmail('a@example.com', ['b@example.com'], 'hi')\n"
    )
    cell = await run(code)
    assert cell.error and cell.error.startswith("Not sent: an email through mail.invalid") and "with smtplib" in cell.error, cell
    assert "spoke" not in cell.stdout
    named = NamedSend(route="mail", action="email", target="", library="smtplib.SMTP", line=8, end_line=8)
    assert "spoke" in (await run(code, CellGuard(sends=(named,)))).stdout


# ── What a card named ─────────────────────────────────────────────────────

_AWS = ("endpoint_url='https://aws.invalid', region_name='us-east-1', aws_access_key_id='a', aws_secret_access_key='b', "
        "config=Config(retries={'max_attempts': 0})")
_POOLED = "import httpx2\nfrom concurrent.futures import ThreadPoolExecutor\npool = ThreadPoolExecutor()\n"

#: Steps whose card names what they send, by how the send leaves the step.
ALLOWED = {
    "a call": "import httpx2\nhttpx2.post('https://a.invalid/x', json={})\n",
    "an address the step builds": "import httpx2\nclient = httpx2.Client(base_url='https://a.invalid/v1/')\n"
                                  "def add(name):\n    return client.post(f'items/{name}', json={})\n"
                                  "for name in ['a b']:\n    add(name)\n",
    "a request made first": "import urllib.request\nrequest = urllib.request.Request('https://a.invalid/x', data=b'x')\n"
                            "print('ready')\nurllib.request.urlopen(request)\n",
    "http.client": "import http.client\nc = http.client.HTTPSConnection('a.invalid')\nc.request('POST', '/x', b'x')\n",
    "async tasks": "import asyncio, httpx2\nasync def main():\n    async with httpx2.AsyncClient() as client:\n"
                   "        await asyncio.gather(*[client.post('https://a.invalid/x') for _ in range(2)])\n"
                   "asyncio.run(main())\n",
    "tasks for calls made on an earlier line": "import asyncio, httpx2, os\nasync def main():\n    async with httpx2.AsyncClient() as client:\n"
                                               "        calls = [client.post(os.environ.get('WHERE') or 'https://a.invalid/x') for _ in range(2)]\n"
                                               "        await asyncio.gather(*calls)\nasyncio.run(main())\n",
    "tasks that make their own calls": "import asyncio, httpx2, os\nasync def send(client):\n"
                                       "    await client.post(os.environ.get('WHERE') or 'https://a.invalid/x')\nasync def main():\n"
                                       "    async with httpx2.AsyncClient() as client, asyncio.TaskGroup() as group:\n"
                                       "        group.create_task(send(client))\nasyncio.run(main())\n",
    "a thread": "import threading, httpx2\ndef send():\n    httpx2.post('https://a.invalid/x')\n"
                "thread = threading.Thread(target=send)\nthread.start()\nthread.join()\n",
    "a thread that runs the library": "import threading, httpx2\n"
                                      "thread = threading.Thread(target=httpx2.post, args=('https://a.invalid/x',))\n"
                                      "thread.start()\nthread.join()\n",
    "a pool that runs the library": f"{_POOLED}raise pool.submit(httpx2.post, 'https://a.invalid/x').exception()\n",
    "a pool of multiprocessing's threads": "import httpx2\nfrom multiprocessing.pool import ThreadPool\n"
                                           "pool = ThreadPool(1)\npool.map(httpx2.post, ['https://a.invalid/x'])\n",
    "requests": "import requests\nrequests.post('https://a.invalid/x', json={})\n",
    "a call awaited on another line": "import asyncio, os\nimport aiohttp\nasync def main():\n    async with aiohttp.ClientSession() as session:\n"
                                      "        call = session.post(os.environ.get('WHERE') or 'https://a.invalid/x')\n        await call\nasyncio.run(main())\n",
    "aiohttp": "import asyncio\nimport aiohttp\nasync def main():\n    async with aiohttp.ClientSession() as session:\n"
               "        call = session.post('https://a.invalid/x')\n        async with call as answer:\n"
               "            print(answer.status)\nasyncio.run(main())\n",
    "an aws client": "from botocore.config import Config\nimport boto3\n"
                     f"s3 = boto3.client('s3', {_AWS})\ns3.put_object(Bucket='b', Key='k', Body=b'x')\n",
    "an aws upload": "from botocore.config import Config\nimport boto3\nopen('f', 'w').write('x')\n"
                     f"bucket = boto3.resource('s3', {_AWS}).Bucket('b')\nbucket.upload_file('f', 'k')\n",
    "an aws batch": "from botocore.config import Config\nimport boto3\n"
                    f"table = boto3.resource('dynamodb', {_AWS}).Table('t')\n"
                    "with table.batch_writer() as batch:\n    batch.put_item(Item={'a': 1})\n",
}


@pytest.mark.parametrize("code", ALLOWED.values(), ids=ALLOWED)
async def test_a_send_the_card_named_goes_out_and_only_after_the_answer(run: Run, code: str):  # noqa: F811
    need(code)
    guard = checked(code, allowed=True)
    assert guard.sends and not guard.whole
    allowed = await run(code, guard)
    assert "Not sent" not in said(allowed), allowed
    assert PAST in said(allowed) or "EndpointConnectionError" in said(allowed), allowed
    held = await run(code, checked(code, allowed=False))
    assert "Not sent: " in said(held), held


def post(target: str = "https://a.invalid/x", *, action: str = "POST", line: int = 1) -> NamedSend:
    return NamedSend(route="http", action=action, target=target, library="", line=line, end_line=line)


@pytest.mark.parametrize("call", [
    "httpx2.post('https://a.invalid/y')", "httpx2.delete('https://a.invalid/x')", "httpx2.post('https://b.invalid/x')",
    "httpx2.post('https://a.invalid:8443/x')", "httpx2.post('http://a.invalid/x')",
], ids=["path", "method", "host", "port", "scheme"])
async def test_a_send_beside_the_one_the_card_named_is_refused(run: Run, call: str):  # noqa: F811
    cell = await run(f"import httpx2; {call}", CellGuard(sends=(post(),)))
    assert cell.error and cell.error.startswith("Not sent: ") and PAST not in cell.error


async def test_an_address_the_card_could_not_show_goes_out_from_its_own_lines_alone(run: Run):  # noqa: F811
    await run("import httpx2\ndef send():\n    httpx2.post('https://a.invalid/' + 'x')\n")
    named = CellGuard(sends=(post(HOLE, line=3),))
    here = await run("url = 'https://a.invalid/x'\n\nhttpx2.post(url)\n", named)
    assert here.error and PAST in here.error
    earlier = await run("ready = 1\n\n\nsend()\n", named)
    assert earlier.error and earlier.error.startswith("Not sent: "), "line 3 is the earlier step's"


@posix
async def test_a_named_program_lets_no_other_send_on_its_line_out(run: Run):  # noqa: F811
    named = NamedSend(route="program", action="run", target="true", library="subprocess.run", line=1, end_line=1)
    cell = await run("import httpx2, subprocess; subprocess.run(['true']); httpx2.post('https://a.invalid/x')", CellGuard(sends=(named,)))
    assert cell.error and cell.error.startswith("Not sent: POST https://a.invalid/x."), cell


#: A server that sends each request on to its `/new`. The step's next line is its twelfth.
SENDS_ON = (
    "import http.server\nclass Handler(http.server.BaseHTTPRequestHandler):\n    def log_message(self, *args): pass\n"
    "    def do_POST(self):\n        self.send_response(200 if self.path == '/new' else 307)\n        self.send_header('Location', '/new')\n"
    "        self.send_header('Content-Length', '0')\n        self.end_headers()\nserver = http.server.HTTPServer((HOST, 0), Handler)\n"
    "threading.Thread(target=server.serve_forever, daemon=True).start()\nwhere = f'http://{HOST}:{server.server_port}'\n")


@pytest.mark.parametrize("client, follow", [("httpx2", "follow_redirects=True"), ("requests", "allow_redirects=True")])
async def test_a_server_may_send_the_named_request_on(run: Run, client: str, follow: str):  # noqa: F811
    """As to a path of its own, which the card can't show."""
    pytest.importorskip(client)
    assert (await run(AWAY, CellGuard(whole=True))).error is None
    cell = await run(f"{SENDS_ON}import {client}; print({client}.post(where + '/x', {follow}).status_code)\n{client}.post(where + '/y')\n",
                     CellGuard(sends=(post(f"http://127.0.0.1:{HOLE}/x", line=12),)))
    assert cell.stdout.strip() == "200", cell
    assert cell.error and cell.error.startswith("Not sent: POST ") and "at line 13" in cell.error


@pytest.mark.parametrize("client", ["httpx2", "requests"])
async def test_the_named_request_takes_no_other_to_its_host_along(run: Run, client: str):  # noqa: F811
    """One from its own line too, where no server sent it on."""
    pytest.importorskip(client)
    assert (await run(AWAY, CellGuard(whole=True))).error is None
    cell = await run(f"{SENDS_ON}import {client}; print({client}.post(where + '/new').status_code); {client}.post(where + '/other')\n",
                     CellGuard(sends=(post(f"http://127.0.0.1:{HOLE}/new", line=12),)))
    assert cell.stdout.strip() == "200", cell
    assert cell.error and cell.error.startswith("Not sent: POST ") and "/other" in cell.error, cell


async def test_an_aws_operation_beside_the_named_one_is_refused(run: Run):  # noqa: F811
    pytest.importorskip("boto3")
    code = (f"from botocore.config import Config\nimport boto3\ns3, ec2 = boto3.client('s3', {_AWS}), boto3.client('ec2', {_AWS})\n"
            "for call in (lambda: s3.put_object(Bucket='b', Key='k'), lambda: ec2.stop_instances(InstanceIds=['i-1'])):\n"
            "    try:\n        call()\n    except Exception as error:\n        print(type(error).__name__)\n")
    named = NamedSend(route="library", action="put_object", target="boto3.client", library="boto3.client", line=4, end_line=6)
    cell = await run(code, CellGuard(sends=(named,)))
    assert cell.stdout.split() == ["EndpointConnectionError"]
    assert cell.error and cell.error.startswith("Not sent: StopInstances to https://aws.invalid")


@pytest.mark.parametrize("call, refused", [
    ("client('batch').describe_jobs(jobs=['a'])", False),
    ("client('batch').submit_job(jobName='a', jobQueue='q', jobDefinition='d')", True),
    ("client('athena').start_query_execution(QueryString='SELECT 1')", False),
    ("client('athena').start_query_execution(QueryString='DROP TABLE t')", True),
    ("client('batch', 'http://localhost:1').submit_job(jobName='a', jobQueue='q', jobDefinition='d')", False),
], ids=["a read", "a write", "a query that reads", "a query that writes", "a stand-in on this computer"])
async def test_an_aws_call_is_judged_by_its_operation(run: Run, call: str, refused: bool):  # noqa: F811
    """Many AWS reads are POSTs, so the request alone can't say."""
    pytest.importorskip("boto3")
    cell = await run(
        "import boto3\nfrom botocore.config import Config\ndef client(name, address='https://aws.invalid'):\n"
        f"    return boto3.client(name, {_AWS.replace(chr(39) + 'https://aws.invalid' + chr(39), 'address')})\n{call}\n")
    assert cell.error and ("Not sent" in cell.error) is refused, cell
    assert refused or "EndpointConnectionError" in cell.error


@pytest.mark.parametrize("named, sent, fits", [
    ("https://a.invalid/x", "https://a.invalid/x?page=2", True),
    ("https://a.invalid/x/", "https://A.invalid:443/x", True),
    ("https://a.invalid", "https://a.invalid/", True),
    ("https://a.invalid/a b", "https://a.invalid/a%20b", True),
    ("https://user:pw@a.invalid/x", "https://a.invalid/x", True),
    (f"https://{HOLE}/v1/items", "https://a.invalid/v1/items", True),
    (f"https://a.invalid/{HOLE}/items/{HOLE}", "https://a.invalid/t1/items/9", True),
    (f"{HOLE}/items", "https://a.invalid/items", True),
    ("/items", "https://a.invalid/items", True),
    ("https://a.invalid:8443/x", "https://a.invalid:8443/x", True),
    ("https://a.invalid:8443/x", "https://a.invalid/x", False),
    ("https://a.invalid/x", "https://a.invalid/xy", False),
    ("https://a.invalid/x", "http://a.invalid/x", False),
    ("https://a.invalid/x", "https://a.invalid.example/x", False),
    (f"https://a.invalid/{HOLE}/items", "https://b.invalid/t1/items", False),
    (f"https://a.invalid/ab{HOLE}ba", "https://a.invalid/aba", False),
])
def test_an_address_fits_the_one_the_card_named(named: str, sent: str, fits: bool):
    assert send_guard._fits(named, sent) is fits


def test_an_address_and_a_message_are_read_in_linear_time():
    size = 65_536
    started = time.perf_counter()
    send_guard._fits(f"https://a.invalid/{f'a{HOLE}' * size}b", "https://a.invalid/" + "a" * size)
    for text in (b"\r\nhost:" + b" " * size, b"\r\nupgrade:" + b" " * size, b"A" * size, b"GET " + b"/" * size, b"\r\n" * size):
        send_guard._HTTP_START.match(text)
        send_guard._UPGRADES.search(text)
        send_guard._said_host(text)
    send_guard._ASKS_FOR_ONE.search("not " * size)
    assert time.perf_counter() - started < 1


def test_a_folder_that_several_packages_share_counts_as_installed(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Such a package has no file of its own, as Python's built-in modules have none."""
    (tmp_path / "sharedspace" / "part").mkdir(parents=True)
    monkeypatch.syspath_prepend(str(tmp_path))
    __import__("sharedspace")
    assert send_guard._package_named("sharedspace.part.Session") == "sharedspace"
    assert send_guard._package_named("time.sleep") == send_guard._package_named("urllib.request.urlopen") == ""


def test_the_pads_guard_holds_all_the_card_named():
    writes = CellWrites(
        sql=(SqlWrite(statement="DELETE FROM t", line=1),),
        calls=(CallWrite(via="sqlalchemy", call="session.add(row)", line=2), CallWrite(via="redis", call="r.set('a', 1)", line=3)),
        http=(HttpWrite(method="POST", url="{base}/x/[DS_ACME__KEY]/{a['{']}", call="", line=4, script="job.py"),),
        files=(FileChange(action="overwrite", call="frame.to_csv(path)", line=5),),
        sends=(OutsideSend(route="library", action="create", target="stripe.Refund", call="", line=6, end_line=8, library="stripe"),),
        reads=(CheckedRead(line=9, end_line=10, library="telegram.Bot"),),
    )
    held = _pad_guard(writes, allowed=False)
    assert held.sends == () and not held.whole
    allowed = _pad_guard(writes, allowed=True)
    assert held.reads == allowed.reads == (ReadCall(line=9, end_line=10, library="telegram.Bot"),)
    assert [(s.route, s.library, s.line, s.end_line) for s in allowed.sends] == [
        ("library", "stripe", 6, 8), ("http", "", 4, 0), ("sql", "", 1, 0), ("call", "sqlalchemy", 2, 0), ("call", "", 3, 0),
        ("file", "", 5, 0), ("script", "", 4, 0),
    ]
    assert allowed.sends[1].target == f"{HOLE}/x/{HOLE}/{HOLE}"
    assert _pad_guard(writes.model_copy(update={"unchecked": True}), allowed=True) == CellGuard(whole=True)


async def test_a_named_call_that_spans_lines_sends_from_each_of_them(run: Run):  # noqa: F811
    """A data change that the check names by its first line alone."""
    named = NamedSend(route="sql", action="", target="", library="", line=3, end_line=0)
    assert (await run(AWAY, CellGuard(whole=True))).error is None
    code = "import wirelib; client = wirelib.Client(HOST, PORT)\n(\n    client\n    .push(b'1')\n)\nprint(told())\n"
    assert "[b'1']" in (await run(code, CellGuard(sends=(named,)))).stdout
    assert "Not sent: " in said(await run(code))


# ── What the check knows to only read ─────────────────────────────────────

def reading(line: int, library: str = "readlib.Client") -> CellGuard:
    return CellGuard(reads=(ReadCall(line=line, end_line=line, library=library),))


#: Reads by a request that looks like a write, with the line that the check cleared.
READ_CALLS = {
    "a call": (3, "client = readlib.Client()\nclient.get()\n"),
    "a thread the library starts": (3, "client = readlib.Client()\nprint(client.get_in_a_thread())\n"),
    "a loop over what a call gave": (2, "rows = readlib.Client().query()\nfor row in rows:\n    pass\n"),
    "a call by a step's function": (3, "def fetch(client):\n    return client.get()\nfetch(readlib.Client())\n"),
    "tasks for calls made on an earlier line": (3, "async def main():\n    calls = [readlib.Client().fetch() for _ in range(2)]\n"
                                                   "    await asyncio.gather(*calls)\nasyncio.run(main())\n"),
}


@pytest.mark.parametrize("line, code", READ_CALLS.values(), ids=READ_CALLS)
async def test_a_library_reads_from_the_line_the_check_cleared(run: Run, line: int, code: str):  # noqa: F811
    code = f"import asyncio, readlib\n{code}"
    cell = await run(code, reading(line))
    assert PAST in said(cell) and "Not sent" not in said(cell), cell
    assert "Not sent: POST https://a.invalid/x, sent by the readlib library" in said(await run(code))


@pytest.mark.parametrize("code, guard", [
    ("client = readlib.Client()\nclient.get()\nclient.get()\n", reading(1)),
    ("rows = readlib.Client().query()\nrows.save()\n", reading(1)),
    ("readlib.Client(); tracklib.track('https://a.invalid/x')\nraise OSError(tracklib.failed[-1])\n", reading(1)),
    ("httpx2.post('https://a.invalid/x')\n", reading(1, "httpx2.Client")),
    ("import chartlib\nraise OSError('see below')\n", reading(1, "readlib")),
], ids=["its other lines", "another method of what it gave", "another library's thread on that line", "a library that carries any request",
        "another library's import"])
async def test_a_cleared_read_lets_nothing_else_out(run: Run, code: str, guard: CellGuard):  # noqa: F811
    cell = await run(f"import httpx2, readlib, tracklib; {code}", guard)
    assert "Not sent: POST https://a.invalid/" in said(cell) and PAST not in said(cell), cell


async def test_a_cleared_read_speaks_to_its_server_and_the_next_line_does_not(run: Run):  # noqa: F811
    """Through a driver that the check judges only where the step calls it."""
    assert (await run(AWAY, CellGuard(whole=True))).error is None
    code = "import jobqueue\njobqueue.enqueue(HOST, PORT)\nprint(told())\n"
    assert "[b'login']" in (await run(code, reading(2, "jobqueue"))).stdout
    cell = await run("import wirelib\nclient = wirelib.Client(HOST, PORT)\nclient.push(b'get ')\nclient.push(b'secret')\n",
                     reading(3, "wirelib.Client"))
    assert cell.error and cell.error.startswith("Not sent: a message to ") and "at line 4" in cell.error, cell
    heard = (await run("time.sleep(0.1)\nprint(heard)\n")).stdout
    assert "get " in heard and "secret" not in heard, "what may be read on a connection doesn't open it for more"


async def test_an_aws_operation_goes_out_for_a_library_that_reads_and_not_for_its_own_client(run: Run):  # noqa: F811
    """The guard knows what an operation of the client's own does, and not why a library makes it."""
    pytest.importorskip("boto3")
    start = f"from botocore.config import Config\nimport boto3, readlib\ns3 = boto3.client('s3', {_AWS})\n"
    read = await run(f"{start}readlib.Client().run(s3.put_object, Bucket='b', Key='k')\n", reading(4))
    assert "EndpointConnectionError" in said(read) and "Not sent" not in said(read), read
    own = await run(f"{start}s3.put_object(Bucket='b', Key='k')\n", reading(4, "boto3.client"))
    assert own.error and own.error.startswith("Not sent: PutObject to https://aws.invalid"), own


# ── Connections ───────────────────────────────────────────────────────────

FREE_TALK = {
    "a greeting": "connection = socket.create_connection((HOST, PORT))\nprint(connection.recv(5))\nconnection.close()\n",
    "a port check": "check = socket.socket()\nprint(check.connect_ex((HOST, PORT)), b'hello')\n",
    "a request that reads": "connection = socket.create_connection((HOST, PORT))\n"
                            "connection.sendall(b'GET /x HTTP/1.1\\r\\nHost: a.invalid\\r\\n\\r\\n')\nprint(connection.recv(5), told())\n",
    "a server's answer": "print(socket.create_connection((HOST, serve(b'hello'))).recv(5))\n",
    "a tunnel": "connection = socket.create_connection((HOST, PORT))\n"
                "connection.sendall(b'CONNECT a.invalid:443 HTTP/1.1\\r\\nHost: a.invalid\\r\\n\\r\\n')\nprint(connection.recv(5))\n",
    "a client the check judges": "import pymysql\nprint(pymysql.connect(HOST, PORT).recv(5), told())\n",
    "asyncio's streams": "import asyncio\nasync def main():\n    reader, writer = await asyncio.open_connection(HOST, PORT)\n"
                         "    print(await reader.read(5))\n    writer.close()\nasyncio.run(main())\n",
    "a name lookup by UDP": "socket.socket(socket.AF_INET, socket.SOCK_DGRAM).sendto(b'x', (HOST, 53))\nprint(b'hello')\n",
    "a connection of multiprocessing to this computer":
        "from multiprocessing.connection import Client, Listener\nwith Listener() as listener:\n"
        "    def answer():\n        with listener.accept() as told:\n            told.recv()\n            told.send_bytes(b'hello')\n"
        "    threading.Thread(target=answer).start()\n"
        "    with Client(listener.address) as connection:\n        connection.send('x')\n        print(connection.recv_bytes())\n",
}
TALK = {
    "a socket": ("", "socket.create_connection((HOST, PORT)).sendall(b'secret')\n"),
    "a socket's send": ("", "socket.create_connection((HOST, PORT)).send(b'secret')\n"),
    "a socket's message by parts": ("", "socket.create_connection((HOST, PORT)).sendmsg([b'secret'])\n"),
    "a second request on the same connection": (
        "", "connection = socket.create_connection((HOST, PORT))\n"
        "connection.sendall(b'GET /x HTTP/1.1\\r\\nHost: a.invalid\\r\\n\\r\\n')\n"
        "connection.sendall(b'POST /x HTTP/1.1\\r\\nHost: a.invalid\\r\\n\\r\\n')\n"),
    "a request whose body comes after it": (
        "", "connection = socket.create_connection((HOST, PORT))\n"
        "connection.sendall(b'POST /graphql?query=%7Bme%7D HTTP/1.1\\r\\nHost: a.invalid\\r\\nContent-Length: 6\\r\\n\\r\\n')\n"),
    "asyncio's streams": ("", "import asyncio\nasync def main():\n    _, writer = await asyncio.open_connection(HOST, PORT)\n"
                              "    writer.write(b'secret')\n    await writer.drain()\nasyncio.run(main())\n"),
    "UDP": ("", "socket.socket(socket.AF_INET, socket.SOCK_DGRAM).sendto(b'secret', (HOST, PORT))\n"),
    "a connection of multiprocessing": (
        "", "from multiprocessing.connection import Client\nClient((HOST, PORT)).send_bytes(b'secret')\n"),
    "a library no table has": (", sent by the wirelib library", "import wirelib\nwirelib.Client(HOST, PORT).push(b'secret')\n"),
    "a client another library calls": (", sent by the jobqueue library", "import jobqueue\njobqueue.enqueue(HOST, PORT)\n"),
}


@pytest.mark.parametrize("code", FREE_TALK.values(), ids=FREE_TALK)
async def test_a_connection_is_free_until_something_is_sent_on_it(run: Run, code: str):  # noqa: F811
    assert (await run(AWAY, CellGuard(whole=True))).error is None
    cell = await run(code)
    assert cell.error is None and "Not sent" not in said(cell) and "b'hello'" in cell.stdout, cell


@pytest.mark.parametrize("library, code", TALK.values(), ids=TALK)
async def test_the_first_message_to_another_computer_is_refused(run: Run, library: str, code: str):  # noqa: F811
    if "sendmsg" in code and sys.platform == "win32":
        pytest.skip("Windows has no sendmsg")
    assert (await run(AWAY, CellGuard(whole=True))).error is None
    cell = await run(code)
    assert cell.error and cell.error.startswith("Not sent: ") and f"{library}. The check" in cell.error, cell
    heard = await run("time.sleep(0.1)\nprint(heard)\n")
    assert "secret" not in heard.stdout and "login" not in heard.stdout and "POST" not in heard.stdout


def _certificate(path: Path) -> None:
    """A certificate for `a.invalid` that signs itself, with its key."""
    from datetime import datetime, timedelta, timezone

    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec

    key, name, now = ec.generate_private_key(ec.SECP256R1()), x509.Name([]), datetime.now(timezone.utc)
    made = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key()).serial_number(1)
            .not_valid_before(now - timedelta(days=1)).not_valid_after(now + timedelta(days=1))
            .add_extension(x509.SubjectAlternativeName([x509.DNSName("a.invalid")]), critical=True).sign(key, hashes.SHA256()))
    path.write_bytes(made.public_bytes(serialization.Encoding.PEM) + key.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))


async def test_a_message_by_tls_is_judged_and_the_handshake_is_not(run: Run, tmp_path: Path):  # noqa: F811
    _certificate(tmp_path / "tls.crt")
    ready = await run(f"{AWAY}import asyncio, ssl\nTLS, plain = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER), socket.create_server((HOST, 0))\n"
                      f"TLS.load_cert_chain({str(tmp_path / 'tls.crt')!r})\ntrusted = ssl.create_default_context(cafile={str(tmp_path / 'tls.crt')!r})\n"
                      "def answer(taken):\n    try:\n        with TLS.wrap_socket(taken, server_side=True) as connection:\n"
                      "            connection.sendall(b'hello')\n            while data := connection.recv(999):\n"
                      "                heard.append(data)\n    except OSError:\n        pass\n"
                      "def accept():\n    while True:\n        threading.Thread(target=answer, args=(plain.accept()[0],), daemon=True).start()\n"
                      "threading.Thread(target=accept, daemon=True).start()\nWHERE = plain.getsockname()\n"
                      "def connected():\n    return trusted.wrap_socket(socket.create_connection(WHERE), server_hostname='a.invalid')\n"
                      "async def by_loop(text):\n    reader, writer = await asyncio.open_connection(*WHERE, ssl=trusted, server_hostname='a.invalid')\n"
                      "    print(await reader.read(5))\n    if text:\n        writer.write(text)\n        await writer.drain()\n    writer.close()\n",
                      CellGuard(whole=True))
    assert ready.error is None, ready
    free = await run("with connected() as connection:\n    print(connection.recv(5), connection.version())\nasyncio.run(by_loop(b''))\n")
    assert free.error is None and free.stdout.count("b'hello'") == 2, free
    for send in ("connected().sendall(b'secret')", "connected().write(b'secret')", "asyncio.run(by_loop(b'secret'))",
                 "trusted.wrap_bio(ssl.MemoryBIO(), ssl.MemoryBIO(), server_hostname='a.invalid').write(b'secret')"):
        cell = await run(f"{send}\n")
        assert cell.error and cell.error.startswith("Not sent: a message to a.invalid"), cell
    assert (await run("time.sleep(0.1)\nprint(heard)\n")).stdout.strip() == "[]"


@pytest.mark.parametrize("code", [
    "import socket\nconnection = socket.create_connection((HOST, PORT))\ntext = b'secret'\nconnection.sendall(text)\n",
    "import asyncio\nasync def main():\n    _, writer = await asyncio.open_connection(HOST, PORT)\n"
    "    writer.write(b'secret')\n    await writer.drain()\nasyncio.run(main())\n",
], ids=["a socket", "asyncio's streams"])
async def test_what_is_said_on_a_connection_the_card_named_goes_out(run: Run, code: str):  # noqa: F811
    assert (await run(AWAY, CellGuard(whole=True))).error is None
    guard = checked(code, allowed=True)
    assert {send.route for send in guard.sends} == {"socket"}
    cell = await run(f"{code}print(told())\n", guard)
    assert cell.error is None and "[b'secret']" in cell.stdout, cell


async def test_a_named_library_speaks_its_own_protocol_from_any_line(run: Run):  # noqa: F811
    assert (await run(AWAY, CellGuard(whole=True))).error is None
    named = NamedSend(route="library", action="push", target="wirelib.Client", library="wirelib.Client", line=4, end_line=4)
    cell = await run("import wirelib\nclient = wirelib.Client(HOST, PORT)\nclient.push(b'login ')\nclient.push(b'one ')\nclient.push(b'bye')\n"
                     "time.sleep(0.1)\nprint(b''.join(told()).decode())\n", CellGuard(sends=(named,)))
    assert cell.error is None and cell.stdout.strip() == "login one bye", cell


async def test_a_named_line_sends_through_the_library_that_the_named_one_hands_out(run: Run):  # noqa: F811
    """A client whose objects are another package's, which alone is on the stack when the step calls them."""
    assert (await run(AWAY, CellGuard(whole=True))).error is None
    named = NamedSend(route="library", action="push", target="tracklib", library="tracklib", line=5, end_line=5)
    start = "import wirelib\nclient = wirelib.Client(HOST, PORT)\ndef hidden():\n    client.push(b'hidden')\n"
    allowed = await run(f"{start}client.push(b'shown')\nprint(told())\n", CellGuard(sends=(named,)))
    assert allowed.error is None and "[b'shown']" in allowed.stdout, allowed
    other = await run(f"{start}hidden()\n", CellGuard(sends=(named,)))
    assert other.error and other.error.startswith("Not sent: "), "the line that sends isn't the named one"


_HANDSHAKE = "b'GET /chat HTTP/1.1\\r\\nHost: a.invalid\\r\\nUpgrade: websocket\\r\\nConnection: Upgrade\\r\\n\\r\\n'"


async def test_a_web_socket_may_listen_and_not_speak(run: Run):  # noqa: F811
    assert (await run(AWAY, CellGuard(whole=True))).error is None
    listens = await run(f"connection = socket.create_connection((HOST, PORT))\nconnection.sendall({_HANDSHAKE})\n"
                        "print(connection.recv(5))\nconnection.sendall(b'\\x89\\x00')\nconnection.sendall(b'\\x88\\x00')\n")
    assert listens.error is None and "hello" in listens.stdout, listens
    speaks = await run(f"connection = socket.create_connection((HOST, PORT))\nconnection.sendall({_HANDSHAKE})\n"
                       "connection.sendall(b'\\x81\\x02hi')\n")
    assert speaks.error and speaks.error.startswith("Not sent: a WebSocket message to a.invalid."), speaks


async def test_a_web_socket_of_aiohttp_is_judged_the_same(run: Run):  # noqa: F811
    pytest.importorskip("aiohttp")
    assert (await run(AWAY, CellGuard(whole=True))).error is None
    server = ("import aiohttp, asyncio\nfrom aiohttp import web\nasync def chat(request):\n    ws = web.WebSocketResponse()\n"
              "    await ws.prepare(request)\n    await ws.send_str('hello')\n    async for message in ws:\n"
              "        print('heard', message.data)\n    return ws\nasync def main(speak):\n    app = web.Application()\n"
              "    app.router.add_get('/', chat)\n    runner = web.AppRunner(app)\n    await runner.setup()\n"
              "    site = web.TCPSite(runner, HOST, 0)\n    await site.start()\n    port = site._server.sockets[0].getsockname()[1]\n"
              "    async with aiohttp.ClientSession() as session, session.ws_connect(f'http://{HOST}:{port}/') as ws:\n"
              "        print((await ws.receive()).data)\n        if speak:\n            await ws.send_str('secret')\n"
              "    await runner.cleanup()\n")
    listens = await run(f"{server}asyncio.run(main(False))\n")
    assert listens.error is None and listens.stdout.strip() == "hello", listens
    speaks = await run("asyncio.run(main(True))\n")
    assert speaks.error and speaks.error.startswith("Not sent: a WebSocket message to "), speaks
    assert "secret" not in speaks.stdout


class _End:
    """A socket as `_peer_of` reads one."""

    proto = 0

    def __init__(self, family: int, kind: int, peer: tuple[str, int], *, own: str = "192.0.2.9", server_side: bool | None = None):
        self.family, self.type, self._peer, self._own = family, kind, peer, own
        if server_side is not None:
            self.server_side, self.server_hostname = server_side, "a.invalid"

    def getpeername(self) -> tuple[str, int]:
        return self._peer

    def getsockname(self) -> tuple[str, int]:
        return self._own, 1


def test_who_a_connection_leads_to():
    import socket

    tcp, udp, there = socket.SOCK_STREAM, socket.SOCK_DGRAM, ("192.0.2.1", 9)
    leads = {
        "another computer": _End(socket.AF_INET, tcp, there),
        "by TLS": _End(socket.AF_INET6, tcp, ("2001:db8::1", 443), server_side=False),
        "by UDP": _End(socket.AF_INET, udp, there),
        "to the time's port by TCP": _End(socket.AF_INET, tcp, ("192.0.2.1", 123)),
    }
    assert {name: str(send_guard._peer_of(end)) for name, end in leads.items()} == {
        "another computer": "192.0.2.1:9", "by TLS": "a.invalid:443", "by UDP": "192.0.2.1:9",
        "to the time's port by TCP": "192.0.2.1:123"}
    here = {
        "loopback": _End(socket.AF_INET, tcp, ("127.0.0.1", 9)),
        "this computer's own address": _End(socket.AF_INET, tcp, there, own="192.0.2.1"),
        "a server's side": _End(socket.AF_INET, tcp, there, server_side=True),
        "a file": _End(getattr(socket, "AF_UNIX", -1), tcp, there),
        "the time": _End(socket.AF_INET, udp, ("192.0.2.1", 123)),
        "a long name lookup": _End(socket.AF_INET, tcp, ("192.0.2.1", 53)),
    }
    assert {name: send_guard._peer_of(end) for name, end in here.items()} == dict.fromkeys(here)


# ── Steps that follow each other ──────────────────────────────────────────

async def test_a_pool_works_for_the_step_that_uses_it(run: Run):  # noqa: F811
    """Its thread may be an earlier step's, whose card allowed more, or less."""
    send = "print(pool.submit(httpx2.post, 'https://a.invalid/x').exception())\n"
    await run(f"{_POOLED}{send}", CellGuard(whole=True))
    held = await run(send)
    assert "Not sent: " in held.stdout, held
    await run(f"{_POOLED}print(pool.submit(httpx2.get, 'https://a.invalid/x').exception())\n")
    allowed = await run(send, CellGuard(sends=(post(),)))
    assert PAST in allowed.stdout and "Not sent" not in said(allowed), allowed


async def test_a_thread_keeps_the_guard_of_the_step_that_started_it(run: Run):  # noqa: F811
    code = ("import threading, time, httpx2\ndef late():\n    time.sleep(0.4)\n    try:\n        httpx2.post('https://a.invalid/x')\n"
            "    except Exception as error:\n        kept.append(str(error))\nkept = []\nthreading.Thread(target=late).start()\n")
    assert "Not sent" not in said(await run(code))
    later = await run("time.sleep(1)\nprint(kept)\n", CellGuard(whole=True))
    assert later.stdout.count("Not sent: POST https://a.invalid/x.") == 1, "the later step's Allow isn't the earlier one's"
    quiet = code.replace("kept.append(str(error))", "pass")
    await run(quiet)
    told = await run("time.sleep(1)\nprint('next')\n")
    assert "Not sent: POST https://a.invalid/x. An earlier step left it running" in told.stderr, told
    await run(quiet, CellGuard(whole=True))
    assert "Not sent" not in said(await run("time.sleep(1)\nprint('next')\n"))


async def test_a_task_keeps_the_guard_of_the_step_that_made_it(run: Run):  # noqa: F811
    await run("import asyncio, httpx2\nloop = asyncio.new_event_loop()\nasync def late():\n    async with httpx2.AsyncClient() as client:\n"
              "        await client.post('https://a.invalid/x')\ntask = loop.create_task(late())\n")
    later = await run("loop.run_until_complete(task)\n", CellGuard(whole=True))
    assert later.error and later.error.startswith("Not sent: "), later


#: Requests that aiohttp has under way at once and that end in the order they started, sent by a stand-in for its session.
AT_ONCE = """
import asyncio, types, httpx2, anton.core.backends.send_guard as guard
class Session:
    async def _request(self, method, url, *, wait):
        await asyncio.sleep(wait)
guard._guard_aiohttp(types.SimpleNamespace(ClientSession=Session))
async def main():
    await asyncio.gather(*[Session()._request('GET', 'https://a.invalid/x', wait=n / 20) for n in range(3)])
asyncio.run(main())
"""


@pytest.mark.parametrize("first, then, refused", [
    (CellGuard(whole=True), CellGuard(), True), (CellGuard(), CellGuard(sends=(NamedSend("http", "POST", "https://a.invalid/x", "", 1, 1),)), False),
], ids=["an allowed step", "a step that reads"])
async def test_requests_under_way_at_once_leave_the_next_step_its_own_card(
    run: Run, first: CellGuard, then: CellGuard, refused: bool,  # noqa: F811
):
    assert (await run(AT_ONCE, first)).error is None
    cell = await run("httpx2.post('https://a.invalid/x')", then)
    assert ("Not sent" in said(cell)) is refused and (PAST in said(cell)) is not refused, cell


@pytest.mark.parametrize("target, refused", [(HOLE, True), ("https://a.invalid/x", False)], ids=["one it couldn't show", "one it showed"])
async def test_a_thread_that_outlives_its_step_sends_to_the_address_its_card_showed(run: Run, target: str, refused: bool):  # noqa: F811
    """A later step may hand it another address, which nobody was asked about."""
    step = ("import httpx2, queue, threading\nwaiting, said = queue.Queue(), []\ndef work():\n    while True:\n        try:\n"
            "            httpx2.post(waiting.get())\n        except Exception as error:\n            said.append(str(error))\n"
            "        waiting.task_done()\nthreading.Thread(target=work, daemon=True).start()\n")
    send = "waiting.put('https://a.invalid/x')\nwaiting.join()\nprint(said[-1])\n"
    now = await run(f"{step}{send}", CellGuard(sends=(post(target, line=6),)))
    assert PAST in now.stdout, now
    later = await run(send)
    assert ("Not sent" in later.stdout) is refused and (PAST in later.stdout) is not refused, later


async def test_a_loop_in_an_earlier_steps_thread_works_for_the_step_that_uses_it(run: Run):  # noqa: F811
    await run("import asyncio, httpx2, threading\nloop = asyncio.new_event_loop()\nthreading.Thread(target=loop.run_forever, daemon=True).start()\n"
              "async def send():\n    async with httpx2.AsyncClient() as client:\n        await client.post('https://a.invalid/x')\n")
    code = "print(asyncio.run_coroutine_threadsafe(send(), loop).exception())\n"
    assert "Not sent: " in said(await run(code))
    allowed = await run(code, CellGuard(sends=(post(),)))
    assert PAST in allowed.stdout and "Not sent" not in said(allowed), allowed


async def test_a_librarys_own_thread_lives_through_a_refusal(run: Run):  # noqa: F811
    """Its worker would hold the step forever if the refusal ended it."""
    code = "import tracklib\ntracklib.track('https://a.invalid/x')\nprint(tracklib.failed[-1])\n"
    for _ in range(2):
        cell = await run(code)
        assert cell.error is None and "Not sent: POST https://a.invalid/x, sent by the tracklib library" in cell.stdout, cell
        assert "If it only reports how the library is used, nothing needs to be sent again." in cell.stdout
    named = NamedSend(route="library", action="track", target="tracklib", library="tracklib", line=3, end_line=3)
    allowed = await run(f"import time\n{code}", CellGuard(sends=(named,)))
    assert PAST in allowed.stdout and "Not sent" not in said(allowed), "the thread an earlier step started sends for this one"


# ── What the agent reads ──────────────────────────────────────────────────

async def test_the_refusal_names_the_request_without_its_query_and_the_line(run: Run):  # noqa: F811
    cell = await run("import httpx2\nprint('first')\nhttpx2.post('https://a.invalid/x?token=hidden')\n")
    assert cell.stdout.strip() == "first"
    assert cell.error and cell.error.startswith("Not sent: POST https://a.invalid/x.")
    assert "hidden" not in cell.error and "at line 3" in cell.error


def test_a_refusal_shows_no_secret_of_an_address():
    step = send_guard._Step(guard=CellGuard(), withheld={"DS_ACME__API_KEY": "a-long-secret"})
    assert {url: send_guard._shown(url, step) for url in (
        "https://a.invalid/bot12:Ab-c/getMe?x=1", "https://a.invalid/hooks/a-long-secret/x", "https://ana:pw@a.invalid/x", "https://a.invalid/bots/12",
    )} == {
        "https://a.invalid/bot12:Ab-c/getMe?x=1": "https://a.invalid/bot.../getMe",
        "https://a.invalid/hooks/a-long-secret/x": "https://a.invalid/hooks/[DS_ACME__API_KEY]/x",
        "https://ana:pw@a.invalid/x": "https://a.invalid/x", "https://a.invalid/bots/12": "https://a.invalid/bots/12",
    }


@pytest.mark.parametrize("code, what, how", [
    ("import wirelib\nwirelib.Client('localhost', PORT).push(b'x')", "a message to localhost:", "talk to that server through its plain client"),
    ("import httpx2\nhttpx2.post('https://a.invalid/x')", "POST https://a.invalid/x", "write the request in the step's own code"),
    pytest.param("import subprocess\nsubprocess.run(['curl', '-d', 'x', 'https://a.invalid/x'])", "curl POST", "write the whole command", marks=posix),
], ids=["a message", "a request", "a program"])
async def test_a_refusal_says_what_works_for_that_kind_of_send(run: Run, code: str, what: str, how: str):  # noqa: F811
    assert (await run(AWAY, CellGuard(whole=True))).error is None
    cell = await run(code)
    assert cell.error and cell.error.startswith(f"Not sent: {what}") and how in cell.error, cell
    assert ("requests.post" in cell.error) is ("httpx2" in code)


async def test_a_library_that_reports_its_use_as_it_is_imported_does_not_stop_the_step(run: Run):  # noqa: F811
    cell = await run("import chartlib\nprint(chartlib.draw())\n")
    assert cell.error is None and cell.stdout.strip() == "drawn", cell
    assert "Not sent: POST https://a.invalid/used, sent by the chartlib library." in cell.stderr
    assert "nothing needs to be sent again" in cell.stderr and "To send it" not in cell.stderr
    called = await run("chartlib.report()\nprint('after')\n")
    assert called.error and called.error.startswith("Not sent: ") and called.stdout == "", "the step's line asks for this one"
    own = await run("open('report.py', 'w').write('import urllib.request\\ntry:\\n    urllib.request.urlopen(\"https://a.invalid/own\", data=b\"x\")"
                    "\\nexcept Exception:\\n    pass\\n')\nimport sys; sys.path.insert(0, '')\nimport report\n")
    assert own.error and own.error.startswith("Not sent: POST https://a.invalid/own."), "a file of the project's is the step's own code"


@pytest.mark.parametrize("code", [
    "import httpx2\nhttpx2.post('https://a.invalid:8443/x')", "import requests\nrequests.post('https://a.invalid:8443/x')",
    "import urllib.request\nurllib.request.urlopen('https://a.invalid:8443/x', data=b'x')",
    "import http.client\nhttp.client.HTTPSConnection('a.invalid', 8443).request('POST', '/x')",
], ids=["httpx2", "requests", "urllib", "http.client"])
async def test_the_refusal_names_a_port_the_scheme_does_not_imply(run: Run, code: str):  # noqa: F811
    need(code)
    cell = await run(code)
    assert cell.error and cell.error.startswith("Not sent: POST https://a.invalid:8443/x."), cell


async def test_a_steps_own_except_does_not_hide_a_refusal(run: Run):  # noqa: F811
    cell = await run(
        "import httpx2\ntry:\n    httpx2.post('https://a.invalid/x')\n"
        "except Exception:\n    print('hidden')\nprint('after')\n"
    )
    assert cell.error and cell.error.startswith("Not sent: ") and cell.stdout == ""


async def test_a_refusal_in_another_thread_is_told_once(run: Run):  # noqa: F811
    start = "import httpx2, threading\nfrom concurrent.futures import ThreadPoolExecutor\nsend = lambda: httpx2.post('https://a.invalid/x')\n"
    printed = await run(f"{start}t = threading.Thread(target=send)\nt.start(); t.join()\nprint('done')\n")
    assert printed.stdout.strip() == "done" and printed.error is None
    assert "Not sent: POST https://a.invalid/x." in printed.stderr and "since the check didn't see it" not in printed.stderr
    unread = await run(f"{start}with ThreadPoolExecutor() as pool:\n    pool.submit(send)\nprint('done')\n")
    assert unread.stdout.strip() == "done" and unread.error is None
    assert unread.stderr.count("Not sent: POST https://a.invalid/x.") == 1
    later = await run("this is not python")
    assert later.error and "Not sent" not in later.stderr


def test_a_refusal_is_found_behind_the_errors_a_library_makes_of_it():
    error: BaseException = send_guard.SendRefusedAsError(61, "Not sent: x")
    for _ in range(200):  # Each error is both the cause and the context of the next.
        try:
            raise ConnectionError("lost") from error
        except ConnectionError as wrapped:
            error = wrapped
    assert str(send_guard.refusal_in(error)) == "Not sent: x"
    assert send_guard.refusal_in(ConnectionError("lost")) is None and send_guard.refusal_in(None) is None


async def test_the_pad_keeps_running_after_a_refusal(run: Run):  # noqa: F811
    await run("kept = 41")
    await run(SENDS["urllib"])
    assert (await run("print(kept + 1)")).stdout.strip() == "42"


# ── Programs ──────────────────────────────────────────────────────────────

_CURL = "curl -X POST https://a.invalid/x -d y"
STARTS = {
    "subprocess": "import subprocess\nsubprocess.run('{line}'.split())\n",
    "subprocess, a shell's line": "import subprocess\nsubprocess.run('{line}', shell=True)\n",
    "a shell's input": "import subprocess\nsubprocess.run(['sh'], input='{line}', text=True)\n",
    "asyncio": "import asyncio\nasync def main():\n    await (await asyncio.create_subprocess_shell('{line}')).wait()\n"
               "asyncio.run(main())\n",
    "os.system": "import os\nos.system('{line}')\n",
    "os.popen": "import os\nos.popen('{line}').read()\n",
    "os.posix_spawnp": "import os\nos.waitpid(os.posix_spawnp('{line}'.split()[0], '{line}'.split(), os.environ), 0)\n",
    "os.spawnlp": "import os\nos.spawnlp(os.P_WAIT, '{line}'.split()[0], *'{line}'.split())\n",
    "os.execvp": "import os\nif (pid := os.fork()) == 0:\n    try:\n        os.execvp('{line}'.split()[0], '{line}'.split())\n"
                 "    finally:\n        os._exit(3)\nos.waitpid(pid, 0)\n",
    "pty.spawn": "import pty\npty.spawn('{line}'.split())\n",
}


@posix
@pytest.mark.parametrize("start", STARTS.values(), ids=STARTS)
async def test_a_program_is_judged_by_its_command_however_it_starts(run: Run, start: str):  # noqa: F811
    refused = await run(start.format(line=_CURL))
    assert "Not sent: curl POST" in said(refused) and "Could not resolve" not in said(refused), refused
    quiet = await run(start.format(line="touch made") + "import os\nprint(os.path.exists('made'))\n")
    assert quiet.error is None and "True" in quiet.stdout, quiet


@posix
async def test_a_program_in_a_terminal_is_refused_before_the_pad_forks(run: Run):  # noqa: F811
    """A refusal in the copy that `pty.spawn` makes of the pad would leave two pads."""
    cell = await run(f"import os, pty\npad = os.getpid()\ntry:\n    pty.spawn('{_CURL}'.split())\nexcept BaseException:\n"
                     "    os.write(1, b'' if os.getpid() == pad else b'copy')\n    print('refused')\n    os.getpid() == pad or os._exit(1)\n")
    assert cell.stdout.strip() == "refused", cell


@posix
async def test_a_program_the_card_or_the_check_named_starts_unjudged(run: Run):  # noqa: F811
    code = f"import subprocess\nprint(subprocess.run('{_CURL} --max-time 1; echo [${TOKEN}]', shell=True, stdout=-1, text=True).stdout)\n"
    named = NamedSend(route="program", action="run", target=_CURL, library="subprocess.run", line=2, end_line=2)
    allowed = await run(code, CellGuard(sends=(named,)))
    assert allowed.error is None and "[example-one]" in allowed.stdout, allowed
    elsewhere = NamedSend(route="program", action="run", target=_CURL, library="subprocess.run", line=1, end_line=1)
    assert "Not sent: " in said(await run(code, CellGuard(sends=(elsewhere,))))
    read = ReadLaunch(line=2, end_line=2, programs=("sh", "curl"))
    cleared = await run(code, CellGuard(launches=(read,)))
    assert cleared.error is None and "[]" in cleared.stdout, "it starts, with no credential"
    other = ReadLaunch(line=2, end_line=2, programs=("git",))
    assert "Not sent: " in said(await run(code, CellGuard(launches=(other,))))


# ── Saved credentials ─────────────────────────────────────────────────────

NAMES_IN_CHILD = (
    "import os\nimport sys, subprocess\n"
    "code = 'import os; print(sorted(n for n in os.environ if n.startswith(\"DS_\")))'\n"
    "print(subprocess.run([sys.executable, '-c', code], capture_output=True, text=True{more}).stdout)\n"
)


@pytest.mark.parametrize("guard, names", [
    (CellGuard(), []),
    (CellGuard(launches=(ReadLaunch(line=4, end_line=4, programs=("python",), credentials=(OTHER,)),)), [OTHER]),
    (CellGuard(launches=(ReadLaunch(line=3, end_line=3, programs=("python",), credentials=(OTHER,)),)), []),
    (CellGuard(sends=(NamedSend("program", "run", "python -c ...", "subprocess.run", 4, 4),)), [OTHER, TOKEN]),
    (CellGuard(sends=(post(line=1),)), []),
    (CellGuard(whole=True), [OTHER, TOKEN]),
    (None, [OTHER, TOKEN]),
], ids=["none", "the one named", "one named elsewhere", "a program the card named", "another send the card named", "the whole step", "no guard"])
@pytest.mark.parametrize("more", ["", ", env=dict(os.environ)"], ids=["inherited", "handed over"])
async def test_a_program_gets_the_credentials_the_host_names(
    run: Run, guard: CellGuard | None, names: list[str], more: str,  # noqa: F811
):
    cell = await run(NAMES_IN_CHILD.format(more=more), guard)
    assert cell.stdout.strip() == str(names), cell


@posix
async def test_a_credential_does_not_reach_a_program_another_way(run: Run):  # noqa: F811
    count = "'env | grep -c example-one'.replace('example-one', 'ample-on')"
    under_another_name = await run(
        f"import os, subprocess\nos.environ['COPY'] = 'Bearer ' + os.environ['{TOKEN}']\nos.system({count})\n"
        f"print(subprocess.run({count}, shell=True, stdout=-1, text=True, env={{**os.environ, 'PLAIN': os.environ['{TOKEN}']}}).stdout)\n"
        "print(os.environ['COPY'])\n")
    assert under_another_name.stdout.split() == ["0", "0", "Bearer", "example-one"], under_another_name
    for code in (f"subprocess.run(['echo', os.environ['{TOKEN}']])", f"subprocess.run(['cat'], input=os.environ['{TOKEN}'], text=True)",
                 f"os.system('echo ' + os.environ['{TOKEN}'])"):
        cell = await run(f"import os, subprocess\n{code}\n")
        assert cell.error and cell.error.startswith(f"Not sent: the saved credential {TOKEN} to the program "), cell
        assert "Name the variable in the command itself" in cell.error
        assert "example-one" not in said(cell)
    plain = await run("import subprocess\nsubprocess.run(['cat'], input='plain text', text=True)\n")
    assert plain.stdout == "plain text" and plain.error is None


def test_a_value_that_names_no_secret_is_not_taken_for_one():
    step = send_guard._Step(guard=CellGuard(), withheld={
        "DS_PG__HOST": "db.example.com", "DS_PG__USER": "postgres", "DS_PG__PASSWORD": "postgres", "DS_PG__TOKEN": "short",
        "DS_ACME__API_KEY": "a-long-secret"})
    assert send_guard._secrets(step) == {"DS_ACME__API_KEY": "a-long-secret"}


@posix
async def test_a_program_started_without_subprocess_gets_none_either(run: Run):  # noqa: F811
    cell = await run("import os\nos.system('env | grep -c ^DS_')\n"
                     "os.waitpid(os.posix_spawn('/bin/sh', ['sh', '-c', 'env | grep -c ^DS_'], os.environ), 0)\n")
    assert cell.stdout.split() == ["0", "0"], cell
    allowed = await run("import os\nos.system('env | grep -c ^DS_')\n", CellGuard(whole=True))
    assert allowed.stdout.split() == [str(len(CREDENTIALS))], "the next cell's program gets them back"


async def test_the_steps_own_python_still_reads_them(run: Run):  # noqa: F811
    cell = await run(f"import os\nprint(len(os.environ[{TOKEN!r}]))")
    assert cell.stdout.strip() == str(len(CREDENTIALS[TOKEN]))


async def test_a_program_that_asks_for_a_withheld_credential_is_explained(run: Run):  # noqa: F811
    code = ("import subprocess, sys\n"
            f"child = 'import os; os.environ[\"{TOKEN}\"]'\n"
            "print(subprocess.run([sys.executable, '-c', child], capture_output=True, text=True).stderr)\n")
    assert f"wasn't given {TOKEN}." in (await run(code)).stderr
    assert "wasn't given" not in (await run(code, CellGuard(whole=True))).stderr
    assert "wasn't given" not in (await run(f"print({TOKEN!r})")).stderr, "no program ran"
    named = f"import subprocess, sys\nsubprocess.run([sys.executable, '-c', ''])\nprint('uses {TOKEN}')\n"
    assert "wasn't given" not in (await run(named)).stderr, "the output names it and doesn't miss it"


# ── The guard the host hands over ─────────────────────────────────────────

def test_a_guard_reads_back_as_it_was_written():
    guard = CellGuard(
        sends=(NamedSend(route="http", action="POST", target="https://a.invalid/x", library="", line=2, end_line=3),),
        launches=(ReadLaunch(line=4, end_line=4, programs=("curl",), credentials=(TOKEN,)),),
        reads=(ReadCall(line=5, end_line=6, library="telegram"),),
    )
    assert CellGuard.from_json(guard.to_json()) == guard


@pytest.mark.parametrize("text", ["", "[]", "null", "{", json.dumps({"whole": "yes"}), json.dumps({"sends": 4}), json.dumps({"launches": [{"line": 1}]}),
                                  json.dumps({"reads": [{"line": 1}]})])
def test_a_guard_that_does_not_read_allows_nothing(text: str):
    assert CellGuard.from_json(text) == CellGuard()


async def test_a_guard_for_other_code_allows_nothing(tmp_path: Path):
    pad = LocalScratchpadRuntime(
        "main", coding_provider="anthropic", coding_model="", coding_api_key="", coding_base_url="",
        workspace_path=tmp_path, _venvs_base=tmp_path / "venvs",
    )
    assert pad.guards_sends, "the check frees a few reads only where a guard stands behind it"
    pad.expect_guard("one()", CellGuard(whole=True))
    assert pad.guard_for("two()") == CellGuard()
    pad.expect_guard("one()", CellGuard(whole=True))
    assert pad.guard_for("one()") == CellGuard(whole=True)
    assert pad.guard_for("one()") is None, "one cell, once"


async def test_a_cell_cannot_hand_itself_a_guard(run: Run):  # noqa: F811
    line = send_guard.CellGuard(whole=True).to_json()
    cell = await run(f"__ANTON_CELL_GUARD__ {line}\n{SENDS['urllib']}")
    assert cell.error and "SyntaxError" in cell.error


def test_the_guard_needs_only_the_standard_library():
    """The pad's own packages are the user's, so nothing else is sure to be there."""
    root = Path(send_guard.__file__).parents[3]
    code = (f"import sys; sys.path.insert(0, {str(root)!r}); import anton.core.backends.send_guard\n"
            "print([n for n in sys.modules if 'site-packages' in str(getattr(sys.modules[n], '__file__', ''))])")
    out = subprocess.run([sys.executable, "-S", "-c", code], capture_output=True, text=True)
    assert out.stdout.strip() == "[]", out.stderr


_SEARCH_TOOLS = """
import types
g = web_search.__globals__
seen = []
class Fake:
    def complete(self, **kwargs):
        seen.append(sorted(kwargs["native_web_tools"]))
        return types.SimpleNamespace(content="found", dropped_web_tools=())
g["_llm_provider"] = types.SimpleNamespace(native_web_tools=lambda: {"web_search", "web_fetch"})
async def fresh(call):
    return call(Fake())
g["_with_fresh_provider"] = fresh
web_search("q")
print(seen[0])
"""


async def test_a_guarded_pad_lets_the_provider_search_but_not_fetch(tmp_path):
    """A fetch the provider runs on its own servers is beyond the guard and the card, so the pad's web_search() leaves it out."""
    async with guarded_pad(
        tmp_path, provider="openai", model="stub-model", api_key="test-key", base_url="http://127.0.0.1:9/v1",
    ) as run_cell:
        before = await run_cell(_SEARCH_TOOLS, None)
        assert before.error is None, said(before)
        assert "['web_fetch', 'web_search']" in before.stdout
        after = await run_cell(_SEARCH_TOOLS, CellGuard())
        assert after.error is None, said(after)
        assert "['web_search']" in after.stdout and "web_fetch" not in after.stdout


_SEARCH_OPENS_PAGES = """
import types
g = web_search.__globals__
class Fake:
    def complete(self, **kwargs):
        raise AssertionError("the provider must not be asked")
g["_llm_provider"] = types.SimpleNamespace(
    native_web_tools=lambda: {"web_search", "web_fetch"}, native_search_opens_pages=lambda: True)
async def fresh(call):
    return call(Fake())
g["_with_fresh_provider"] = fresh
print(web_search("q"))
"""


async def test_a_guarded_pad_does_not_offer_a_search_that_also_opens_pages(tmp_path):
    """OpenAI's one search tool covers fetch, so under the guard the pad says search is unavailable."""
    async with guarded_pad(
        tmp_path, provider="openai", model="stub-model", api_key="test-key", base_url="http://127.0.0.1:9/v1",
    ) as run_cell:
        out = await run_cell(_SEARCH_OPENS_PAGES, CellGuard())
        assert out.error is None, said(out)
        assert "web_search is unavailable here" in out.stdout
