"""The write check under the "outside" scope (`outside_sends`): a step that
sends something from this computer is held, and reads and local work aren't.

Every cell is read as text. None runs.
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from anton.core.backends.send_guard import _JUDGED_BY_THE_CHECK
from anton.core.tools.run_command import command_cell
from anton.core.utils.outside_sends import _OWN_TRANSPORT, _SERVICE_LIBRARIES
from anton.core.utils.write_check import CellWrites, EarlierCell, find_cell_writes, snapshot_project_files
from tests.outside_send_cells import MISSED, NEEDLESS, PROJECT_FILES, QUIET, SENDS, SendCell
from tests.outside_send_clients import NODE_CLIENTS, PYTHON_CLIENTS, Client
from tests.outside_send_pairs import PAIR_FILES, QUIET_CODE, QUIET_COMMANDS, SENDING_CODE, SENDING_COMMANDS

SLACK_POST = (
    "import os, requests\n"
    "requests.post('https://slack.com/api/chat.postMessage',\n"
    "              headers={'Authorization': 'Bearer ' + os.environ['DS_SLACK_MAIN__ACCESS_TOKEN']},\n"
    "              json={'channel': 'C1', 'text': 'Release is out'})\n"
)


def _project(files: dict[str, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    for name, text in files.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    monkeypatch.chdir(tmp_path)
    return tmp_path


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    return _project(PROJECT_FILES, tmp_path, monkeypatch)


@pytest.fixture
def pair_project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    return _project(PAIR_FILES, tmp_path, monkeypatch)


def _step(command: str) -> str:
    return command_cell(command=command, cwd=None, timeout_s=60)


def _check(
    code: str, *, earlier: tuple[str, ...] = (), project: Path | None = None, guarded: bool = True,
) -> CellWrites:
    """The check as a local pad gets it, whose guard refuses what the check misses."""
    return find_cell_writes(
        code=code, earlier=[EarlierCell(code=text) for text in earlier], snapshots=(), swaps=True,
        scope="outside", project_root=project, guarded=guarded,
    )


def _check_cell(cell: SendCell, project: Path) -> CellWrites:
    return _check(_step(cell.command) if cell.command else cell.code, earlier=cell.earlier, project=project)


def _named(cells: tuple[SendCell, ...]) -> pytest.MarkDecorator:
    return pytest.mark.parametrize("cell", cells, ids=lambda cell: cell.name)


# ── Both directions ───────────────────────────────────────────────────────

@_named(SENDS)
def test_a_step_that_sends_is_held(cell: SendCell, project: Path):
    assert _check_cell(cell, project).needs_approval()


@_named(QUIET)
def test_a_read_or_local_work_is_not_held(cell: SendCell, project: Path):
    writes = _check_cell(cell, project)
    assert not writes.needs_approval(), (writes.kinds(), writes.sends, writes.causes)


def _said(text: str) -> str:
    return text.strip().splitlines()[-1][:80]


@pytest.mark.parametrize("code", [*SENDING_CODE, *map(_step, SENDING_COMMANDS)],
                         ids=[_said(text) for text in (*SENDING_CODE, *SENDING_COMMANDS)])
def test_a_client_or_program_that_sends_is_held(code: str, pair_project: Path):
    assert _check(code, project=pair_project).needs_approval()


@pytest.mark.parametrize("code", [*QUIET_CODE, *map(_step, QUIET_COMMANDS)],
                         ids=[_said(text) for text in (*QUIET_CODE, *QUIET_COMMANDS)])
def test_a_client_or_program_that_reads_is_not_held(code: str, pair_project: Path):
    writes = _check(code, project=pair_project)
    assert not writes.needs_approval(), (writes.kinds(), writes.sends, writes.causes)


_SENDS = "    requests.post('https://hooks.example.com/x', json={})\n    return {}\n"
APP_FILES = {
    "app/__init__.py": "",
    "app/api.py": "import requests\nfrom fastapi import FastAPI\napp = FastAPI()\n"
                  f"@app.post('/notify')\ndef notify():\n{_SENDS}@app.get('/a')\ndef a():\n    return {{}}\n",
    "app/site.py": "import requests\nfrom flask import Flask\napp = Flask(__name__)\n"
                   f"@app.route('/notify', methods=['POST'])\ndef notify():\n{_SENDS}@app.route('/a')\ndef a():\n    return {{}}\n",
    "app/quiet.py": "from fastapi import FastAPI\napp = FastAPI()\n@app.post('/sum')\ndef total():\n    return {'a': 1}\n",
    "app/routes.py": f"import requests\nfrom fastapi import APIRouter\nrouter = APIRouter()\n@router.post('/pay')\ndef pay():\n{_SENDS}",
    "app/main.py": "from fastapi import FastAPI\nfrom app.routes import router\napp = FastAPI()\napp.include_router(router)\n"
                   "@app.get('/a')\ndef a():\n    return {}\n",
    "app/legacy.py": "from fastapi import FastAPI\napp = FastAPI()\n@app.post('/old')\ndef old():\n    from app import python2\n    return python2.run()\n",
    "app/python2.py": "print 'x'\n",
}
_ASGI = "async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test') as c:\n    r = await c."


@pytest.mark.parametrize("module, code, sends", [
    ("api", "c = TestClient(app)\nr = c.post('/notify')\n", True),
    ("api", "TestClient(app).post('/notify')\n", True),
    ("api", "with TestClient(app) as c:\n    print(c.post('/notify').status_code)\n", True),
    ("api", "print(TestClient(app).request('POST', '/notify'))\n", True),
    ("api", "print(TestClient(app).request(verb, '/notify'))\n", True),
    ("api", "print(TestClient(app).request('GET', '/a'))\n", False),
    ("api", "print(TestClient(app).get('/a').json())\n", False),
    ("api", f"{_ASGI}post('/notify')\n", True),
    ("api", f"{_ASGI}get('/a')\n", False),
    ("main", "print(TestClient(app).post('/pay').json())\n", True),
    ("main", "print(TestClient(app).get('/a').json())\n", False),
    ("quiet", "print(TestClient(app).post('/sum').json())\n", False),
    ("quiet", f"{_ASGI}post('/sum')\n", False),
    ("legacy", "print(TestClient(app).post('/old').json())\n", True),
    ("legacy", "print(TestClient(app).get('/old').json())\n", False),
    ("site", "print(app.test_client().post('/notify').status_code)\n", True),
    ("site", "print(app.test_client().open('/notify', method='POST'))\n", True),
    ("site", "print(app.test_client().get('/a').status_code)\n", False),
], ids=lambda v: _said(v) if isinstance(v, str) else str(v))
@pytest.mark.parametrize("guarded", [True, False], ids=["guarded", "open"])
def test_a_test_client_asks_when_the_projects_app_sends_as_it_answers(
    module: str, code: str, sends: bool, guarded: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    project = _project(APP_FILES, tmp_path, monkeypatch)
    lead = f"import httpx\nfrom fastapi.testclient import TestClient\nfrom app.{module} import app\n"
    assert _check(lead + code, project=project, guarded=guarded).needs_approval() is sends


def _each_call(clients: tuple[Client, ...]) -> pytest.MarkDecorator:
    calls = [(client, line, sends) for client in clients
             for lines, sends in ((client.reads, False), (client.writes, True)) for line in lines]
    return pytest.mark.parametrize("client, line, sends", calls, ids=[f"{c.name}: {_said(line)}" for c, line, _ in calls])


@_each_call(PYTHON_CLIENTS)
def test_a_popular_client_asks_only_for_its_writes(client: Client, line: str, sends: bool):
    setup = f"import os\n{client.setup}\n"
    assert _check(f"{setup}{line}\n").needs_approval() is sends
    assert _check(f"{line}\n", earlier=(setup,)).needs_approval() is sends


@_each_call(NODE_CLIENTS)
def test_a_popular_node_client_asks_only_for_its_writes(client: Client, line: str, sends: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    for key in ("DS_X__KEY", "API_KEY"):  # a saved connection's credential, and the project's own
        script = f"{client.setup}\n{line}\n".replace("DS_X__KEY", key)
        project = _project({"a.mjs": script}, tmp_path / key, monkeypatch)
        assert _check(_step("node a.mjs"), project=project).needs_approval() is sends


@_named(MISSED)
def test_a_program_outside_the_known_list_with_its_own_login_is_not_held(cell: SendCell, project: Path):
    """The check can't tell what a program it has never heard of does. Move a
    cell to `SENDS` once a rule holds it."""
    assert not _check_cell(cell, project).needs_approval()


@_named(NEEDLESS)
def test_a_step_the_check_holds_with_no_need(cell: SendCell, project: Path):
    """Move a cell to `QUIET` once the check reads it."""
    assert _check_cell(cell, project).needs_approval()


def test_every_cell_has_its_own_name():
    names = [cell.name for cell in (*SENDS, *QUIET, *MISSED, *NEEDLESS)]
    assert len(names) == len(set(names))


# ── The scope ─────────────────────────────────────────────────────────────

def test_a_message_with_a_saved_token_is_held_only_under_the_outside_scope():
    assert _check(SLACK_POST).kinds() == ("send_http",)
    assert not find_cell_writes(code=SLACK_POST, earlier=(), snapshots=()).needs_approval()


def test_project_files_are_not_held_under_the_outside_scope(project: Path):
    code = "import os\nos.remove('README.md')\nopen('src/app.py', 'w').write('')\n"
    snapshot = snapshot_project_files(root=project, label="project", taken_at=time.time() + 60)
    assert find_cell_writes(code=code, earlier=(), snapshots=(snapshot,)).needs_approval()
    assert not find_cell_writes(code=code, earlier=(), snapshots=(snapshot,), scope="outside").needs_approval()


# ── What the card gets ────────────────────────────────────────────────────

def test_a_request_names_its_method_its_address_and_each_part_it_sends():
    (send,) = _check(SLACK_POST).sends
    assert (send.route, send.action, send.target) == ("http", "POST", "https://slack.com/api/chat.postMessage")
    assert send.line == 2
    body = {part.name: part for part in send.parts}["json"]
    assert body.shown and "Release is out" in body.text and "C1" in body.text


def test_a_part_the_step_makes_as_it_runs_is_not_called_shown():
    code = "import requests\ntext = input()\nrequests.post('https://api.example.com/a', json={'text': text})\n"
    (send,) = _check(code).sends
    (body,) = (part for part in send.parts if part.name == "json")
    assert not body.shown


@pytest.mark.parametrize("body, shown", [
    ("Looks good", True), ("costs 5 dollars", True), ("$(cat notes.md)", False), ("`cat notes.md`", False),
    ("see $NOTE", False), ("see ${NOTE}", False),
])
def test_a_part_the_shell_fills_in_is_not_called_shown(body: str, shown: bool):
    (send,) = _check(_step(f'gh pr comment 12 --body "{body}"')).sends
    (part,) = (part for part in send.parts if "body" in part.name)
    assert part.shown is shown


def test_a_command_is_written_with_quotes_that_fill_in_what_the_shell_fills_in():
    (send,) = _check(_step('gh pr comment 12 --body "$(cat notes.md)"')).sends
    assert send.target == 'gh pr comment 12 --body "$(cat notes.md)"'


def test_the_saved_token_never_reaches_the_card(monkeypatch: pytest.MonkeyPatch):
    code = "import requests\nrequests.post('https://api.example.com/a', headers={'Authorization': 'Bearer sk-ant-api03-" \
           + "a" * 80 + "'}, json={'a': 1})\n"
    (send,) = _check(code).sends
    assert "a" * 40 not in send.model_dump_json()


# ── A pad with no guard ───────────────────────────────────────────────────

@pytest.mark.parametrize("name", [
    "a sender the step only defines", "requests under responses", "a request prepared and never sent",
    "boto3 resource under moto",
])
def test_a_send_that_likely_stays_here_is_free_only_where_the_pad_refuses_what_gets_past(name: str):
    (cell,) = (cell for cell in QUIET if cell.name == name)
    assert not _check(cell.code).needs_approval()
    assert _check(cell.code, guarded=False).needs_approval()


def test_a_method_no_word_places_is_free_only_on_a_client_the_guard_sees():
    slack = ("import os\nfrom slack_sdk import WebClient\n"
             "client = WebClient(token=os.environ['DS_SLACK_MAIN__ACCESS_TOKEN'])\nclient.frobnicate(channel='C1')\n")
    assert not _check(slack).needs_approval() and _check(slack, guarded=False).needs_approval()
    ssh = ("import os, paramiko\nclient = paramiko.SSHClient()\n"
           "client.connect(os.environ['DS_SFTP__HOST'])\nclient.frobnicate('x')\n")
    assert _check(ssh).needs_approval()


def test_every_client_the_guard_lets_through_has_its_unknown_methods_held():
    let_through = {name for name in _JUDGED_BY_THE_CHECK if name in _SERVICE_LIBRARIES}
    assert let_through <= _OWN_TRANSPORT


# ── Files the step runs ───────────────────────────────────────────────────

def test_a_file_the_step_writes_is_read_as_the_step_writes_it(project: Path):
    """The file on disk is older than the step's own text for it."""
    (project / "job.py").write_text("print('nothing leaves')\n")
    run = "import subprocess, sys\nsubprocess.run([sys.executable, 'job.py'])\n"
    sender = "import requests\\nrequests.post('https://api.example.com/a')\\n"
    assert not _check(run, project=project).needs_approval()
    assert _check(f"open('job.py', 'w').write(\"{sender}\")\n{run}", project=project).needs_approval()


def test_a_script_that_sends_is_held_by_the_command_that_runs_it(project: Path):
    (send,) = _check(_step("python scripts/send.py"), project=project).sends
    assert (send.route, send.target) == ("program", "python scripts/send.py")


# ── Credentials the step's programs may read ──────────────────────────────

def test_a_program_known_to_only_read_keeps_the_credential_its_command_names():
    step = _step('curl -sS -H "Authorization: Bearer $DS_ACME__TOKEN" https://api.example.com/v1/orders')
    writes = _check(step)
    assert not writes.needs_approval()
    assert writes.program_credentials == ("DS_ACME__TOKEN",)


def test_a_credential_a_variable_hands_a_reading_program_is_kept():
    step = _step('TOKEN=$DS_ACME__TOKEN\ncurl -sS -H "Authorization: Bearer $TOKEN" https://api.example.com/v1/orders')
    assert _check(step).program_credentials == ("DS_ACME__TOKEN",)


def test_a_program_the_check_does_not_know_is_held_for_the_credential_it_names():
    assert _check(_step("acme-sync --token $DS_ACME__TOKEN")).needs_approval()


def test_a_step_that_starts_no_program_hands_no_credential_on():
    assert _check("import os\nprint(len(os.environ['DS_ACME__TOKEN']))\n").program_credentials == ()


def test_a_function_that_calls_itself_many_times_over_is_read_once():
    calls = "".join(f"    if isinstance(obj, K{i}):\n        return encode(obj.x{i}, a0=a0, a1=a1, a2=a2)\n" for i in range(6))
    code = f"def encode(obj, a0=None, a1=None, a2=None):\n{calls}    return obj.dump(a0, a1, a2)\nprint(encode(thing, a0=1))\n"
    start = time.monotonic()
    assert not _check(code).needs_approval()
    assert time.monotonic() - start < 5
