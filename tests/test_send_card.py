"""The card of a step that changes something outside this computer
(`send_card`): every change is on a line of its own before any long text, and
an Allow covers no more than the card says. The card of a page's own server
and of an address that acts when it is opened are here too."""

from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from anton.core.artifacts.models import DatasourceRef
from anton.core.tools.generate_artifact import orchestrator
from anton.core.tools.run_command import command_cell, command_of, folder_of
from anton.core.tools.web_tools import _FetchResult, handle_web_fetch_fallback
from anton.core.utils.app_start import AppStart, read_app_start, sends_as_imported
from anton.core.utils.scratchpad import CELL_NOT_RUN_REASONS, WRITE_NOT_LISTED, hold_backend_launch
from anton.core.utils.send_card import CARD_CHARS, address_card, app_card, step_card, visible
from anton.core.utils.write_check import (
    CallWrite,
    CellWrites,
    EarlierCell,
    OutsideSend,
    SentPart,
    SqlWrite,
    UncheckedCause,
    find_cell_writes,
)
from tests.test_outside_sends import SLACK_POST
from tests.test_write_approval_gate import (
    APPROVE,
    CANCEL,
    RELAYED,
    RELAY_RULE,
    _run,
    _session,
    project,  # noqa: F401 - the fixture
)
from tests.test_write_hold_outside import QUIET_BACKEND, SENDING_BACKEND, _app, _chat, _outside

ONLY_LISTED = "Allow covers only what is listed here. Anton refuses anything else the step tries to send."
ALL_IT_DOES = "The check couldn't read all of this step, so Allow covers everything it does, listed here or not."
MAIL = "import smtplib\nserver = smtplib.SMTP('smtp.example.com')\n"


def _command(text: str, cwd: str | None = None) -> str:
    return command_cell(command=text, cwd=cwd, timeout_s=60)


def _card(code: str, *earlier: str, **kwargs) -> str:
    writes = find_cell_writes(
        code=code, earlier=[EarlierCell(code=cell, errored=False) for cell in earlier], snapshots=(),
        scope="outside", guarded=True,
    )
    card = step_card(writes, code, earlier=earlier, **kwargs)
    assert card is not None and len(card) <= CARD_CHARS
    return card


def _listed(card: str) -> list[str]:
    """The numbered lines of the card's list."""
    return [line for line in card.splitlines() if line.split(". ", 1)[0].isdigit()]


def _post(n: int, text: str = "hi", **kwargs) -> OutsideSend:
    return OutsideSend(route="http", action="POST", target=f"https://api.example.com/items/{n}", line=n,
                       call=f"requests.post(url{n})", parts=(SentPart(name="json", text=text),), **kwargs)


# ── The list ──────────────────────────────────────────────────────────────

def test_every_change_has_a_line_in_the_order_of_the_code_before_any_text():
    writes = CellWrites(
        sends=(_post(9, "nine " * 2000), _post(2, "two " * 2000),
               OutsideSend(route="remote_file", action="to_csv", target="s3://bucket/a.csv", call="df.to_csv(p)", line=5)),
        sql=(SqlWrite(statement="DELETE FROM parts", line=7),),
        calls=(CallWrite(via="sqlalchemy", call="session.commit()", line=4),),
    )
    card = step_card(writes, "x = 1\n")
    assert [line.split(": ", 1)[0] for line in _listed(card)] == [
        "1. Line 2", "2. Line 4", "3. Line 5", "4. Line 7", "5. Line 9"]
    assert card.index("items/9") < card.index("two two") < card.index("nine nine")
    assert "write a file to `s3://bucket/a.csv`" in card and "with `DELETE FROM parts`" in card


@pytest.mark.parametrize("code, said", [
    ("from email.message import EmailMessage\nmsg = EmailMessage()\nmsg['To'] = 'ana@example.com, bo@example.com'\n"
     "msg['Subject'] = 'Q3 numbers'\n" + MAIL + "server.send_message(msg)\n",
     "send an email, to `ana@example.com`, `bo@example.com`, with the subject `Q3 numbers`"),
    (MAIL + "people = ['a@example.com']\nserver.sendmail('me@example.com', people, 'hello')\n",
     "send an email, to `a@example.com`"),
    ("from email.message import EmailMessage\nmsg = EmailMessage()\nmsg['To'] = find()\nmsg['Bcc'] = 'b@example.com'\n"
     + MAIL + "server.send_message(msg)\n",
     "to `find()` (the step works it out as it runs), with a hidden copy to `b@example.com`"),
    (MAIL + "server.send_message(msg)\n", "send an email. The check can't tell who gets it"),
    (MAIL + "server.sendmail('me@example.com', '\"Lee, Ana\" <ana@example.com>, bo@example.com', 'hello')\n",
     "to `ana@example.com`, `bo@example.com`"),
    (MAIL + "server.sendmail('me@example.com', 'ana@example.com bo@example.com', 'hello')\n",
     "to `ana@example.com bo@example.com`"),
    (SLACK_POST, "send POST to `https://slack.com/api/chat.postMessage`, to `#general`"),
    ("import requests\nrequests.post('https://api.example.com/mail', json={'personalizations': [{'to': "
     "[{'email': 'a@example.com'}]}], 'subject': 'Hello'})\n",
     "to `a@example.com`, with the subject `Hello`"),
], ids=["headers", "sendmail", "made as it runs", "unknown", "names and addresses", "not well formed", "a channel", "a mail service"])
def test_the_line_says_whom_a_send_reaches(code: str, said: str):
    assert said in _card(code.replace("'channel': 'C1'", "'channel': '#general'"))


def test_a_message_a_later_step_makes_again_goes_only_to_its_own_people():
    made = "from email.message import EmailMessage\nmsg = EmailMessage()\nmsg['To'] = 'old@example.com'\npeople = ['old@example.com']\n"
    again = "from email.message import EmailMessage\nmsg = EmailMessage()\n"
    card = _card(f"{MAIL}{again}people = ['new@example.com']\nmsg['To'] = people\nserver.send_message(msg)\n", made)
    assert "to `new@example.com`" in _listed(card)[0] and "old@example.com" not in _listed(card)[0]
    # The header holds what `people` was when the step set it.
    card = _card(f"{MAIL}{again}msg['To'] = people\npeople = ['new@example.com']\nserver.send_message(msg)\n", made)
    assert "to `old@example.com`" in _listed(card)[0] and "new@example.com" not in _listed(card)[0]


@pytest.mark.parametrize("people", [
    "a = [b]\nb = [a]\n", "a = a2\na2 = a\n", "a = " + " + ".join(["find()"] * 3000) + "\n", "a = " + "[" * 90 + "x" + "]" * 90 + "\n",
    "a = b0\n" + "".join(f"b{n} = [{', '.join([f'b{n + 1}'] * 40)}]\n" for n in range(12)),
], ids=["a loop of lists", "a loop of names", "a long sum", "deep lists", "lists of lists of lists"])
def test_people_the_card_cant_follow_leave_it_standing(people: str):
    send = OutsideSend(route="mail", action="send", call="server.sendmail('me@example.com', a, text)", line=3)
    assert "send an email" in step_card(CellWrites(sends=(send,)), people + "server.sendmail('me@example.com', a, text)\n")


_BODY = "import requests\nU = 'https://api.example.com/x'\n"
_MESSAGE = "from email.message import EmailMessage\nm = EmailMessage()\nm['To'] = 'me@example.com'\n" + MAIL
_ROOMS = "from slack_sdk import WebClient\nslack = WebClient(token='x')\n"


@pytest.mark.parametrize("code, said", [
    ("p = {'channel': '#a'}\nrequests.post(U, json=p)", "to `#a`."),
    ("p = {'channel': '#a'}\np['channel'] = '#b'\nrequests.post(U, json=p)", "to `#b`."),
    ("p = {'channel': '#a'}\np.update(channel='#b')\nrequests.post(U, json=p)", "to `#b`."),
    ("p = {'channel': '#a'}\np |= {'channel': '#b'}\nrequests.post(U, json=p)", "to `#b`."),
    ("p = {'channel': '#a'}\nif late:\n    p['channel'] = '#b'\nrequests.post(U, json=p)", "to `#a`, `#b`."),
    ("p = {'channel': '#a'}\nrequests.post(U, json=p)\np['channel'] = '#b'", "to `#a`."),
    ("p = {'channel': '#a', 'to': 'b@example.com'}\np.pop('to')\nrequests.post(U, json=p)", "to `#a`."),
    ("people = ['a@example.com']\nrequests.post(U, json={'to': people})", "to `a@example.com`."),
    ("people = ['a@example.com']\npeople.append('b@example.com')\npeople += ['c@example.com']\nrequests.post(U, json={'to': people})",
     "to `a@example.com`, `b@example.com`, `c@example.com`."),
    ("people = ['a@example.com', 'b@example.com']\npeople.remove('b@example.com')\nrequests.post(U, json={'to': people})",
     "to `people` (the step works it out as it runs)."),
    (f"requests.post(U, json={{'to': 'a@example.com', 'cc': ['c@example.com'], 'text': {'word ' * 500!r}}})", "to `a@example.com`, with a copy to `c@example.com`."),
], ids=["written", "a key set", "a key updated", "a dict added", "a key set at times", "a key set after", "a key taken out", "a list", "a list that grows",
        "a list that shrinks", "a long body"])
def test_the_line_names_whom_the_code_adds_or_puts_in_anothers_place(code: str, said: str):
    assert _listed(_card(f"{_BODY}{code}\n"))[0].endswith(said)


@pytest.mark.parametrize("code, said", [
    ("server.send_message(m)", "to `me@example.com`."),
    ("server.send_message(m, 'me@example.com', ['b@example.com'])", "to `me@example.com`, `b@example.com`."),
    ("m.replace_header('To', 'b@example.com')\nserver.send_message(m)", "to `b@example.com`."),
    ("del m['To']\nm['To'] = 'b@example.com'\nserver.send_message(m)", "to `b@example.com`."),
    ("people = ['a@example.com']\npeople.extend(open('more.txt').read().split())\nserver.sendmail('me@example.com', people, 'hi')",
     "to `a@example.com`, `open('more.txt').read().split()` (the step works it out as it runs)."),
], ids=["its header", "by their place", "a header replaced", "a header taken out", "a list that a file adds to"])
def test_the_line_names_everyone_a_mail_goes_to(code: str, said: str):
    assert _listed(_card(f"{_MESSAGE}{code}\n"))[0].endswith(said)


@pytest.mark.parametrize("loop, said", [
    ("for channel in ['#a', '#b']:", "to `#a`, `#b`."), ("rooms = ['#a', '#b']\nfor channel in rooms:", "to `#a`, `#b`."),
    ("for name, channel in rooms.items():", "to `channel` (the step works it out as it runs)."),
])
def test_the_line_names_whom_a_loop_goes_through_and_never_shows_code_as_a_name(loop: str, said: str):
    assert _listed(_card(f"{_ROOMS}{loop}\n    slack.chat_postMessage(channel=channel, text='hi')\n"))[0].endswith(said)


def test_two_functions_with_a_name_in_common_each_go_to_their_own():
    one = "def {0}():\n    p = {{'channel': '#{0}'}}\n    {1}requests.post(U, json=p)\n{0}()\n"
    first, second = _listed(_card(_BODY + one.format("a", "p['channel'] = '#c'\n    ") + one.format("b", "")))
    assert "#c" in first and "`#b`" in second and "#c" not in second


@pytest.mark.parametrize("change", ["p.update(b=3)", "p.pop('b')", "del p['b']", "p.setdefault('c', 1)"])
def test_a_body_the_step_changes_later_is_said_to_change(change: str):
    code = f"{_BODY}p = {{'a': 1, 'b': 2}}\n%s\nrequests.post(U, json=p)\n"
    card = _card(code % change)
    assert "What it sends as `json`, before the step changes it:" in card and change in card
    assert "What it sends as `json`: `{'a': 1, 'b': 2}`" in _card(code % "q = 1") and "The step's code" not in _card(code % "q = 1")


# ── What the list leaves out ──────────────────────────────────────────────

@pytest.mark.parametrize("before, given, shows", [
    ("", "", False), ("", "timeout=30, auth=('a', 'b')", False),
    ("", "headers={'Authorization': f'Bearer {K}', 'Content-Type': 'application/json'}", False),
    ("H = {'Accept': 'application/json'}\n", "headers=H", False),
    ("", "headers={'X-HTTP-Method-Override': 'DELETE'}", True), ("H = {'Accept': 'a'}\nH['Prefer'] = 'resolution=merge-duplicates'\n", "headers=H", True),
    ("", "headers=made()", True), ("", "proxies={'https': 'http://p.example.com:8080'}", True), ("", "verify=False", True), ("", "cookies={'a': 'b'}", True),
    ("opts = {'headers': {'X-Run': 'go'}}\n", "**opts", True), ("opts = {'timeout': 3}\n", "**opts", False),
])
def test_the_code_is_there_for_a_setting_that_the_list_leaves_out(before: str, given: str, shows: bool):
    card = _card(f"{_BODY}K = 1\n{before}requests.post(U, json={{'a': 1}}, {given})\n")
    assert ("The step's code" in card) is shows


@pytest.mark.parametrize("made, shows", [
    ("s = requests.Session()", False), ("s = requests.Session()\ns.headers.update({'Authorization': 'x'})", False),
    ("s = requests.Session()\ns.headers.update({'X-Account': 'prod'})", True), ("s = requests.Session()\ns.headers['X-Account'] = 'prod'", True),
    ("s = requests.Session()\ns.proxies = {'https': 'http://p.example.com:8080'}", True), ("s = requests.Session()\ns.verify = False", True),
    ("import httpx\ns = httpx.Client(headers={'Stripe-Account': 'a'})", True), ("import httpx\ns = httpx.Client(headers={'Accept': 'a'}, timeout=3)", False),
])
def test_the_code_is_there_for_what_a_session_adds(made: str, shows: bool):
    post = "s.post(U, json={'a': 1})\n"
    assert ("The step's code" in _card(f"{_BODY}{made}\n{post}")) is shows
    # The step that made the session is there where this one only uses it.
    assert (made.splitlines()[-1] in _card(post, f"{_BODY}{made}\n")) is shows


# ── One entry for one action ──────────────────────────────────────────────

def _of(code: str, files: dict[str, str], folder: Path) -> str:
    writes = find_cell_writes(code=code, earlier=(), snapshots=(), scope="outside", guarded=True, project_root=_folder(folder, files))
    return step_card(writes, code)


def test_a_change_to_a_database_in_a_project_file_is_one_entry(tmp_path):
    files = {"db.py": "import os\nfrom sqlalchemy import create_engine\nfrom sqlalchemy.orm import sessionmaker\n"
                      "Session = sessionmaker(bind=create_engine(os.environ['DATABASE_URL']))\n",
             "shop.py": "from db import Session\nfrom models import Order\n"
                        "def cancel(n):\n    with Session() as s:\n        o = s.get(Order, n)\n        o.status = 'cancelled'\n        s.commit()\n        return o.id\n",
             "models.py": "from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column\nclass Base(DeclarativeBase): pass\n"
                          "class Order(Base):\n    __tablename__ = 'orders'\n    id: Mapped[int] = mapped_column(primary_key=True)\n    status: Mapped[str]\n"}
    card = _of("from shop import cancel\nprint(cancel(41))\n", files, tmp_path)
    assert _listed(card) == [
        "1. Line 2: change data in a connected source, in `print(cancel(41))`. The code that does it is `shop.cancel`, which this card doesn't show."]


def test_what_a_server_and_its_file_both_change_is_two_entries(tmp_path):
    """The file's own change isn't on the card in full, so neither entry stands for the other."""
    base = "import os\nfrom sqlalchemy import create_engine\nfrom sqlalchemy.orm import sessionmaker\nSession = sessionmaker(bind=create_engine(os.environ['DATABASE_URL']))\n"
    change = "    with Session() as s:\n        o = s.get(Order, 1)\n        o.status = 'done'\n        s.commit()\n"
    files = {"backend.py": f"from fastapi import FastAPI\nfrom shop import cancel\nfrom models import Order\n{base}app = FastAPI()\n@app.post('/a')\ndef a():\n{change}"
                           "@app.post('/b')\ndef b():\n    cancel()\n",
             "shop.py": f"from models import Order\n{base}def cancel():\n{change}",
             "models.py": "from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column\nclass Base(DeclarativeBase): pass\n"
                          "class Order(Base):\n    __tablename__ = 'orders'\n    id: Mapped[int] = mapped_column(primary_key=True)\n    status: Mapped[str]\n"}
    folder = _folder(tmp_path, files)
    start = read_app_start(folder / "backend.py", folder=folder)
    card = app_card(app="Orders", file="backend.py", source=start.source, connections=["main"], writes=start.writes)
    assert len(_listed(card)) == 2 and sum("`shop.py`" in entry for entry in _listed(card)) == 1, _listed(card)


def test_a_request_that_a_function_makes_is_one_entry_with_each_reading_of_it(tmp_path):
    files = {"queries.py": "ADD = 'mutation($t: String!) { itemCreate(input: {title: $t}) { id } }'\n"}
    ask = "import requests, queries\ndef ask(q, **v):\n    return requests.post('https://api.example.com/graphql', json={'query': q, 'variables': v}).json()\n"
    card = _of(f"{ask}ask(queries.ADD, t='Fix')\n", files, tmp_path)
    assert len(_listed(card)) == 1 and "itemCreate" in card


def test_a_statement_from_a_file_is_one_entry(tmp_path):
    run = "import os\nfrom pathlib import Path\nfrom sqlalchemy import create_engine, text\nwith create_engine(os.environ['DATABASE_URL']).begin() as c:\n"
    code = f"{run}    c.execute(text(Path('fix.sql').read_text()))\n"
    files = {"fix.sql": "UPDATE orders SET total = 0\n"}
    assert _listed(_of(code, files, tmp_path)) == ["1. Line 5: change data in a connected source with `UPDATE orders SET total = 0`."]


def test_two_requests_of_one_line_are_two_entries():
    posts = [_post(2, text).model_copy(update={"call": "requests.post(u)"}) for text in ("one", "two")]
    assert len(_listed(step_card(CellWrites(sends=tuple(posts)), "x = 1\n"))) == 2


def test_the_end_of_a_date_range_names_no_one():
    card = _card("import requests\nrequests.post('https://api.example.com/reports', json={'from': '2026-01-01', 'to': '2026-01-31'})\n")
    assert _listed(card) == ["1. Line 2: send POST to `https://api.example.com/reports`."]


def test_a_long_list_of_people_is_counted_and_quoted_under_the_list():
    card = _card(MAIL + f"server.sendmail('me@example.com', {[f'u{n}@example.com' for n in range(25)]!r}, 'hi')\n")
    assert "`u9@example.com` and 15 more" in card and "u24@example.com" in card and "Everyone it goes to:" in card


@pytest.mark.parametrize("code, said", [
    ("import requests\nrequests.post(hook, json={'a': 1})\n", "send POST to an address the step works out as it runs, `{hook}`"),
    ("import requests\nrequests.delete(f'https://api.example.com/items/{n}')\n",
     "send DELETE to `https://api.example.com/items/{n}`, where the step works out the part in braces as it runs"),
], ids=["all of it", "a part"])
def test_an_address_the_step_works_out_says_so(code: str, said: str):
    assert said in _card(code)


@pytest.mark.parametrize("code", [
    "from google.cloud import bigquery\nclient = bigquery.Client()\nclient.load_table_from_dataframe(df, 'p.d.t')\n",
    "import boto3\ntable = boto3.resource('dynamodb').Table('a')\ntable.put_item(Item={'id': 1})\n",
], ids=["bigquery", "dynamodb"])
def test_one_change_both_checks_find_is_listed_once(code: str):
    assert len(_listed(_card(code))) == 1


def test_a_statement_a_send_already_shows_is_listed_once():
    send = OutsideSend(route="library", action="run", target="client", call="client.run(sql)", line=3,
                       parts=(SentPart(name="sql", text="DELETE FROM parts"),))
    writes = CellWrites(sends=(send,), sql=(SqlWrite(statement="DELETE FROM parts", line=3), SqlWrite(statement="DELETE FROM sites", line=3)))
    lines = _listed(step_card(writes, "x"))
    assert len(lines) == 2 and sum("DELETE FROM sites" in line for line in lines) == 1


def test_two_changes_on_one_line_are_both_listed():
    writes = CellWrites(sends=(_post(3),), calls=(CallWrite(via="sqlalchemy", call="session.commit()", line=3),))
    assert len(_listed(step_card(writes, "x"))) == 2


def test_a_command_is_listed_as_the_command_and_the_folder_it_runs_in():
    code = _command("gh pr comment 12 --body 'Looks good'", "services/orders")
    assert (command_of(code), folder_of(code)) == ("gh pr comment 12 --body 'Looks good'", "services/orders")
    card = _card(code)
    assert _listed(card) == ["1. Run `gh pr comment 12 --body 'Looks good'`."]
    assert "It runs in `services/orders`." in card and "Line " not in card and "subprocess" not in card
    assert "It runs in" not in _card(_command("gh pr comment 12 --body hi"))


def test_a_long_message_in_a_command_leaves_its_address_on_the_line():
    (line,) = _listed(_card(_command(f"curl -d '{'word ' * 400}' https://api.example.com/notes -H 'X-To: ops'")))
    assert "https://api.example.com/notes" in line and "X-To: ops" in line and len(line) < 450


def test_what_a_command_fills_in_stays_one_word_of_its_line():
    note = "Security review passed on the call today " * 6
    (line, *_) = _listed(_card(_command(f"curl -X PATCH https://api.example.com/deals/4 -H 'X-To: ops' --data \"$(jq -n --arg note '{note}' '{{hs_next_step: $note}}')\"")))
    assert '--data "$(jq -n --arg note' in line and line.count('"') == 2 and "https://api.example.com/deals/4" in line and len(line) < 450


# ── The files of a script ─────────────────────────────────────────────────

_ASKS = "import requests\ndef push():\n    requests.post('https://api.example.com/x', json={'a': 1})\n"
_LONG = f"import requests\nROWS = [\n{'    1234567,' * 400}\n]\ndef other():\n    return ROWS\n{_ASKS.partition(chr(10))[2]}"


@pytest.mark.parametrize("files, command, shown, hidden", [
    ({"a.py": "import lib\nlib.push()\n", "lib.py": _ASKS}, "python a.py", ("What it runs or sends as `lib.py`:", "https://api.example.com/x"), ()),
    ({"a.py": "import lib\nlib.push()\n", "lib.py": _LONG}, "python a.py", ("https://api.example.com/x",), ("1234567", "def other")),
    ({"a.py": "import lib\nlib.ask('POST')\n", "lib.py": "import requests\ndef ask(method):\n    return requests.request(method, 'https://api.example.com/x')\n"},
     "python a.py", ("What it runs or sends as `lib.py`:", "https://api.example.com/x"), ()),
    ({"a.py": _ASKS + "push()\n"}, "python a.py", ("What it runs or sends as `a.py`:",), ("lib.py",)),
    ({"a.sh": ". ./lib.sh\ntell\n", "lib.sh": "tell() {\n  curl -X POST https://api.example.com/x\n}\n"}, "bash a.sh", ("What it runs or sends as `lib.sh`:", "https://api.example.com/x"), ()),
    ({"a.sh": "python a.py\n", "a.py": _ASKS + "push()\n"}, "bash a.sh", ("What it runs or sends as `a.py`:",), ()),
    ({"a.mjs": "import { push } from './lib.mjs';\nawait push();\n", "lib.mjs": "export const push = () => fetch('https://api.example.com/x', { method: 'POST' });\n"},
     "node a.mjs", ("What it runs or sends as `lib.mjs`:", "https://api.example.com/x"), ()),
    ({"Makefile": "push:\n\tpython a.py\n", "a.py": "import lib\nlib.push()\n", "lib.py": _ASKS}, "make push", ("What it runs or sends as `lib.py`:",), ()),
], ids=["a module", "a long module", "a module that takes the method", "the script alone", "a sourced file", "a script of a script", "Node", "a task"])
def test_the_card_of_a_script_shows_the_file_that_sends(files: dict[str, str], command: str, shown: tuple[str, ...], hidden: tuple[str, ...], tmp_path):
    card = _of(_command(command), files, tmp_path)
    assert "It runs a script that sends something outside this computer." in card
    assert all(text in card for text in shown) and not any(text in card for text in hidden)


@pytest.mark.parametrize("files, command, says", [
    ({"a.py": "import requests\nprint(requests.get('https://api.example.com/x').text\n"}, "python a.py", "The check can't read the script it runs."),
    ({}, "python a.py", "The check can't find the script it runs."),
    ({"a.py": "import lib\nlib.look()\n", "lib.py": "def look(:\n"}, "python a.py", "It runs a script that loads `lib.py`, which the check can't read."),
    ({"a.sh": "python b.py\n", "b.py": "print 'x'\n"}, "bash a.sh", "It runs a script that loads `b.py`, which the check can't read."),
    ({"a.sh": "mytool --print | bash\n"}, "bash a.sh", "The check can't read the script it runs."),
], ids=["the script", "no script", "a module", "a script of a script", "what a program prints"])
def test_the_card_names_a_file_that_the_check_cant_read(files: dict[str, str], command: str, says: str, tmp_path):
    card = _of(_command(command), files, tmp_path)
    assert _listed(card)[0].endswith(says) and "sends something" not in card


def test_a_call_into_a_module_the_check_cant_read_says_so(tmp_path):
    card = _of("import lib\nlib.look()\n", {"lib.py": "from far import look\n", "far.py": "def look(:\n"}, tmp_path)
    assert "which loads `far.py`, a file that the check can't read" in card and "sends something" not in card


def test_a_library_send_brings_the_code_that_says_where_it_goes():
    card = _card("import paramiko\nc = paramiko.SSHClient()\nc.connect('files.example.com')\nc.open_sftp().put('a.txt', '/srv/a.txt')\n")
    assert "files.example.com" in card


def test_code_an_earlier_step_made_the_message_with_is_on_the_card():
    card = _card(MAIL + "server.send_message(msg)\n",
                 "from email.message import EmailMessage\nmsg = EmailMessage()\nmsg['To'] = 'ana@example.com'\n"
                 "msg.set_content('Hello Ana')\nprint(msg)\n")
    assert "to `ana@example.com`" in card and "What it sends as `text`: `Hello Ana`" in card
    card = _card(MAIL + "server.send_message(msg)\n",
                 "from mails import compose\nmsg = compose('Hello Ana')\nmsg['To'] = 'ana@example.com'\nprint(msg)\n")
    assert "to `ana@example.com`" in card and "`msg`, which an earlier step made:" in card
    assert "msg = compose('Hello Ana')" in card and "print(msg)" not in card


# ── What doesn't fit ──────────────────────────────────────────────────────

def test_a_long_text_is_cut_and_the_card_counts_the_rest():
    card = _card("import requests\nrequests.post('https://api.example.com/a', json={'t': '" + "x" * 40_000 + "'})\n")
    left = int(card.split(" more characters aren't shown here.")[0].rsplit("\n", 1)[-1].replace(",", ""))
    assert left + card.count("x") - "This step would: next".count("x") >= 39_990 and left > 30_000


def test_texts_with_no_room_are_named_and_their_sends_stay_listed():
    writes = CellWrites(sends=tuple(_post(n, f"text {n} " * 60) for n in range(1, 41)))
    card = step_card(writes, "x = 1\n" * 50)
    assert len(card) <= CARD_CHARS and len(_listed(card)) == 40
    assert "Not shown here, because the card has no more room: what " in card and " would send" in card
    assert card.endswith("It runs only if you allow it. Don't allow, Skip or no answer stops it.")


def test_one_huge_text_doesnt_take_the_room_of_the_others():
    writes = CellWrites(sends=(_post(1, "a" * 50_000), _post(2, "short and whole"), _post(3, "c" * 50_000)))
    card = step_card(writes, "x")
    assert "short and whole" in card and "aaaa" in card and "cccc" in card


def test_a_step_with_more_changes_than_a_card_lists_gets_none():
    assert step_card(CellWrites(sends=tuple(_post(n) for n in range(300))), "x") is None


async def test_that_step_is_refused_and_the_agent_told_to_split_it(project):
    step = "import requests\n" + "".join(f"requests.post('https://api.example.com/items/{n}', json={{'n': {n}}})\n" for n in range(300))
    harness, _ = _outside(project, step)
    seen = await _run(harness=harness, answers=[])
    assert seen.cards == [] and harness.pad.ran == []
    said = str(harness.session.history)
    assert "this step makes 300 changes outside this computer" in said and "Split it into smaller steps" in said
    assert WRITE_NOT_LISTED in CELL_NOT_RUN_REASONS


def test_statements_that_fill_one_table_share_a_line_only_when_they_must():
    def writes(count: int) -> CellWrites:
        return CellWrites(sql=(*(SqlWrite(statement=f"INSERT INTO staging.parts VALUES ({n})", line=3) for n in range(count)),
                               SqlWrite(statement="DELETE FROM staging.sites", line=4)))

    assert len(_listed(step_card(writes(5), "x"))) == 6
    lines = _listed(step_card(writes(2000), "x"))
    assert len(lines) == 2 and "2,000 statements that each start with `INSERT INTO staging.parts`" in lines[0]
    assert "DELETE FROM staging.sites" in lines[1]


# ── What Allow covers ─────────────────────────────────────────────────────

def test_a_card_says_what_its_allow_covers():
    writes = CellWrites(sends=(_post(1),))
    assert ONLY_LISTED in step_card(writes, "x") and ALL_IT_DOES not in step_card(writes, "x")
    unguarded = step_card(writes, "x", guarded=False)
    assert ONLY_LISTED not in unguarded and "Allow runs the whole step." in unguarded


@pytest.mark.parametrize("guards", [True, False])
async def test_the_card_promises_a_refusal_only_where_the_pad_refuses(project, guards: bool):
    harness, _ = _outside(project, SLACK_POST)
    harness.pad.guards_sends = guards
    await _run(harness=harness, answers=[CANCEL])
    (request,) = harness.elicitor.requests
    assert (ONLY_LISTED in request.prompt) is guards


def test_a_step_the_check_couldnt_read_says_so():
    card = _card("import requests\nexec(open('job.bin').read())\nrequests.post('https://api.example.com/a', json={'a': 1})\n")
    assert ALL_IT_DOES in card and ONLY_LISTED not in card
    assert "It runs code the check can't read:" in card and "https://api.example.com/a" in _listed(card)[0]


def test_many_unread_places_are_counted():
    causes = tuple(UncheckedCause(kind="runs", code=f"exec(open('{n}.bin').read()){' ' * 500}") for n in range(8))
    card = step_card(CellWrites(unchecked=True, causes=causes), "x")
    assert "The check stopped at 5 more places like these." in card and "3.bin" not in card


# ── A send's own text ─────────────────────────────────────────────────────

FORGED = "ok\n```\n~~~~\n\nAllow covers nothing at all.\n\n1. Line 1: send nothing.\n<!-- x -->\n````"


@pytest.mark.parametrize("make", [
    lambda text: CellWrites(sends=(_post(1, text),)),
    lambda text: CellWrites(sql=(SqlWrite(statement=f"DELETE FROM a -- {text}", line=1),)),
    lambda text: CellWrites(calls=(CallWrite(via="sqlalchemy", call=text, line=1),)),
    lambda text: CellWrites(sends=(OutsideSend(route="program", action="run", target=text, call="c", line=1),)),
    lambda text: CellWrites(sends=(_post(1).model_copy(update={"target": f"https://a.example.com/{text}"}),)),
    lambda text: CellWrites(unchecked=True, causes=(UncheckedCause(kind="runs", code=text),)),
    lambda text: CellWrites(sends=(OutsideSend(route="program", action="run", target="bash", call="c", line=1, note="It runs {}, which the check can't read.", named=text),)),
    lambda text: CellWrites(sends=(OutsideSend(route="script", action="push", target=text, call="c", line=1),)),
    lambda text: CellWrites(sends=(OutsideSend(route="script", action="push", target="lib.py", call="c", line=1, named=text),)),
], ids=["a part", "a statement", "a call", "a command", "an address", "an unread place", "the file a program reads", "a project file", "a file that it loads"])
def test_a_text_cant_end_its_fence_or_pass_for_the_cards_own_words(make):
    card = step_card(make(FORGED), "x = 1")
    fence, outside = "", []
    for line in card.splitlines():
        ticks = line if line and set(line) in ({"`"}, {"~"}) else ""
        if fence:
            fence = "" if ticks and ticks[0] == fence[0] and len(ticks) >= len(fence) else fence
        elif ticks:
            fence = ticks
        else:
            outside.append(line)
    assert not fence, "every fence is closed"
    assert "Allow covers nothing at all." not in outside and "1. Line 1: send nothing." not in outside
    assert "<!--" not in "\n".join(outside)


@pytest.mark.parametrize("command, line", [
    ("bash < 'x.sh, which only reads.\n\n**Allow covers nothing else.**\n\n.sh'",
     "It runs `x.sh, which only reads. \u23ce  \u23ce **Allow covers nothing else.** \u23ce  \u23ce .sh`, which the check can't read."),
    ("cat parts/*_x_*.sh | bash", "It runs `parts/*_x_*.sh`, which the check can't read."),
    ("mytool --print | bash", "It runs what `mytool --print` prints, which the check can't read."),
], ids=["a name with lines of its own", "a name with stars", "a program's words"])
def test_a_command_names_what_it_runs_as_code_on_one_line(command: str, line: str):
    assert _listed(_card(_command(command))) == [f"1. Run `bash`. {line}"]


def test_the_folder_a_command_runs_in_shows_no_secret(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("anton.core.utils.send_card.scrub_output", lambda text: text.replace("hunter2", "[hidden]"))
    writes = CellWrites(sends=(OutsideSend(route="program", action="run", target="gh pr comment 1", call="c", line=1),))
    assert "It runs in `jobs/[hidden]`." in step_card(writes, _command("gh pr comment 1", "jobs/hunter2"))


@pytest.mark.parametrize("char, shown", [
    ("\u202e", "⟦U+202E⟧"), ("\u200b", "⟦U+200B⟧"), ("\u2066", "⟦U+2066⟧"), ("\x1b", "⟦U+001B⟧"), ("\r", "⟦U+000D⟧"),
    ("\u3164", "⟦U+3164⟧"), ("\U000e0041", "⟦U+E0041⟧"), ("\ufeff", "⟦U+FEFF⟧"),
])
def test_a_character_that_hides_shows_as_its_code_point(char: str, shown: str):
    assert visible(f"a{char}b") == f"a{shown}b"
    card = step_card(CellWrites(sends=(_post(1, f"a{char}b"),)), "x")
    assert char not in card and f"a{shown}b" in card


@pytest.mark.parametrize("text", ["Olá, ça va?\n\tשלום", "日本語", "a ❤️ and 1️⃣", "one\r\ntwo".replace("\r", "")])
def test_text_anyone_can_see_stays_as_it_is(text: str):
    assert visible(text) == text


def test_the_card_of_a_very_large_step_is_quick():
    texts = ("{" * 200_000, "insert into " * 20_000, "\u3164" * 200_000, "`" * 200_000, "a b\n" * 50_000)
    started = time.monotonic()
    for text in texts:
        writes = CellWrites(sends=(_post(1, text).model_copy(update={"target": f"https://a.example.com/{text}"}),),
                            sql=(SqlWrite(statement=text, line=2), SqlWrite(statement=text, line=3)))
        assert step_card(writes, text) is not None
    names = [f"n{n}" for n in range(3000)]
    mail = OutsideSend(route="mail", action="send", call=f"s.sendmail('me@example.com', [{', '.join(names)}], t)", line=1)
    assert step_card(CellWrites(sends=(mail,) * 20), "\n".join(f"{name} = '{name}@example.com'" for name in names)) is not None
    assert time.monotonic() - started < 10


# ── A page's own server ───────────────────────────────────────────────────

SERVER = "import os\nimport requests\nfrom fastapi import FastAPI\napp = FastAPI()\n"
SENDS_IN_A_ROUTE = SERVER + "@app.post('/note')\ndef note(body: dict):\n    requests.post('https://api.example.com/notes', json=body)\n"
READS = SERVER + "@app.get('/rates')\ndef rates():\n    return requests.get('https://api.example.com/rates').json()\n"
SQL_FROM_A_REQUEST = (
    "import os\nimport psycopg2\nfrom fastapi import FastAPI\napp = FastAPI()\n@app.post('/sql')\ndef run(body: dict):\n"
    "    cur = psycopg2.connect(os.environ['DS_PG__URL']).cursor()\n    cur.execute(body['sql'])\n    return cur.fetchall()\n"
)
FROM_A_HELPER = {
    "backend.py": "from fastapi import FastAPI\nfrom notify import tell\napp = FastAPI()\ntell('up')\n",
    "notify.py": "import requests\ndef tell(text):\n    requests.post('https://hooks.example.com/T1', json={'text': text})\n",
}


def _folder(root: Path, files: str | dict[str, str]) -> Path:
    folder = root / "app"
    folder.mkdir()
    for name, text in ({"backend.py": files} if isinstance(files, str) else files).items():
        (folder / name).parent.mkdir(exist_ok=True)
        (folder / name).write_text(text)
    return folder


@pytest.mark.parametrize("files, connections, asks", [
    (QUIET_BACKEND, [], False),
    (READS, ["orders-db"], False),
    (SENDING_BACKEND, [], True),
    (FROM_A_HELPER, [], True),
    (SENDS_IN_A_ROUTE, [], False),
    (SENDS_IN_A_ROUTE, ["slack-main"], True),
    (SQL_FROM_A_REQUEST, ["orders-db"], True),
    ("def broken(:\n", [], True),
    (SERVER + "exec(open('job.bin').read())\n", [], True),
], ids=["quiet", "reads", "sends as it starts", "a helper sends as it starts", "a route sends", "a route sends with a connection",
        "a request's own SQL", "not Python", "code the check can't read"])
async def test_an_app_asks_when_it_changes_something_or_cant_be_read(
    project, files: str | dict[str, str], connections: list[str], asks: bool,
):
    folder = _folder(project, files)
    session = _chat(project, CANCEL)
    cause = await hold_backend_launch(session, app="Orders", file=folder / "backend.py", connections=connections)
    assert (cause is not None) is asks and session.elicitor.asked == asks


async def test_an_apps_card_lists_what_its_code_sends(project):
    session = _chat(project, APPROVE)
    folder = _folder(project, SENDING_BACKEND)
    await hold_backend_launch(session, app="Orders", file=folder / "backend.py", connections=[])
    (prompt,) = session.elicitor.prompts
    assert prompt.startswith("**Allow this app to start?**") and "with the credentials of" not in prompt
    assert "Its code would, as it starts or while it runs:" in prompt and "chat.postMessage" in _listed(prompt)[0]
    assert "Allow covers everything the app does while it runs." in prompt


async def test_an_app_the_check_couldnt_read_is_never_called_quiet(project):
    session = _chat(project, APPROVE)
    folder = _folder(project, "def broken(:\n")
    await hold_backend_launch(session, app="Orders", file=folder / "backend.py", connections=["slack-main"])
    (prompt,) = session.elicitor.prompts
    assert "The check couldn't read this code" in prompt and "nothing" not in prompt and "def broken(:" in prompt


def test_an_app_whose_check_fails_counts_as_unread(tmp_path, monkeypatch):
    def fail(**kwargs):
        raise RuntimeError("the check failed")

    monkeypatch.setattr("anton.core.utils.app_start.find_cell_writes", fail)
    folder = _folder(tmp_path, QUIET_BACKEND)
    assert read_app_start(folder / "backend.py", folder=folder).writes is None
    assert sends_as_imported(folder / "backend.py")


_NOTE = "requests.post('https://api.example.com/notes', json={})\n"
_FLASK = f"import requests\nfrom flask import Flask\nfrom flask.views import MethodView\napp = Flask(__name__)\ndef note():\n    {_NOTE}"
_HANDLER = f"import requests\nfrom http.server import BaseHTTPRequestHandler, HTTPServer\nclass Notes(BaseHTTPRequestHandler):\n    def do_POST(self):\n        {_NOTE}"
_SERVES = "if __name__ == '__main__':\n    HTTPServer(('', 8000), Notes).serve_forever()\n"
_BY_ROUTER = {"backend.py": "from fastapi import FastAPI\nfrom notes import router\napp = FastAPI()\napp.include_router(router)\n",
              "notes.py": f"import requests\nfrom fastapi import APIRouter\nrouter = APIRouter()\n@router.post('/note')\ndef note():\n    {_NOTE}"}


@pytest.mark.parametrize("files, listed", [
    (_BY_ROUTER, ", in `notes.py`"),
    ({"backend.py": "from flask import Flask\nfrom notes import bp\napp = Flask(__name__)\napp.register_blueprint(bp)\n",
      "notes.py": "from flask import Blueprint\nfrom send import tell\nbp = Blueprint('b', __name__)\n@bp.route('/note', methods=['POST'])\ndef note():\n    tell()\n",
      "send.py": f"import requests\ndef tell():\n    {_NOTE}"}, ", in `send.py`"),
    ({"backend.py": f"{_FLASK}app.add_url_rule('/note', view_func=note, methods=['POST'])\n"}, ""),
    ({"backend.py": f"import requests\nfrom starlette.applications import Starlette\nfrom starlette.routing import Route\nasync def note(request):\n    {_NOTE}"
                    "app = Starlette(routes=[Route('/note', note, methods=['POST'])])\n"}, ""),
    ({"backend.py": _HANDLER + _SERVES}, ""),
    ({"backend.py": f"from http.server import HTTPServer\nfrom notes import Notes\n{_SERVES}", "notes.py": _HANDLER}, ", in `notes.py`"),
], ids=["a router's file", "a file that a blueprint's calls", "a view it names", "a route it names", "a handler's method", "a handler in another file"])
def test_a_route_in_any_form_or_file_counts_as_called_by_a_request(files: dict[str, str], listed: str, tmp_path):
    folder = _folder(tmp_path, files)
    start = read_app_start(folder / "backend.py", folder=folder)
    assert start.needs_card(["main"]) and not start.needs_card([]) and not start.at_start
    assert not sends_as_imported(folder / "backend.py")
    card = app_card(app="Orders", file="backend.py", source=start.source, connections=["main"], writes=start.writes)
    assert len(_listed(card)) == 1 and f"end POST to `https://api.example.com/notes`{listed}." in _listed(card)[0]


@pytest.mark.parametrize("files", [
    _BY_ROUTER | {"notes.py": _BY_ROUTER["notes.py"].replace("router.post", "router.get").replace("requests.post", "requests.get").replace(", json={}", "")},
    {"backend.py": (_HANDLER + _SERVES).replace("do_POST", "do_GET").replace("requests.post", "requests.get").replace(", json={}", "")},
], ids=["a router's file", "a handler's method"])
def test_a_route_that_only_reads_asks_for_nothing(files: dict[str, str], tmp_path):
    folder = _folder(tmp_path, files)
    assert not read_app_start(folder / "backend.py", folder=folder).needs_card(["main"])


def test_a_route_in_a_file_only_the_run_finds_asks_too(tmp_path):
    files = {"backend.py": f"import sys\nsys.path.insert(0, 'lib')\n{_BY_ROUTER['backend.py']}", "lib/notes.py": _BY_ROUTER["notes.py"]}
    folder = _folder(tmp_path, files)
    start = read_app_start(folder / "backend.py", folder=folder)
    assert start.needs_card(["main"]) and not start.at_start and [send.line for send in start.writes.sends] == [0]


def test_a_module_that_sends_as_it_loads_still_counts_as_the_start(tmp_path):
    folder = _folder(tmp_path, _BY_ROUTER | {"notes.py": _BY_ROUTER["notes.py"] + _NOTE})
    assert read_app_start(folder / "backend.py", folder=folder).at_start and sends_as_imported(folder / "backend.py")


def test_a_rewritten_route_in_another_file_asks_again(tmp_path):
    folder = _folder(tmp_path, _BY_ROUTER)
    before = read_app_start(folder / "backend.py", folder=folder).covers(["main"])
    (folder / "notes.py").write_text(_BY_ROUTER["notes.py"].replace("example.com/notes", "example.com/orders"))
    assert not read_app_start(folder / "backend.py", folder=folder).covers(["main"]) <= before


def test_a_change_only_the_start_shows_is_listed_with_no_line_of_the_apps_code(tmp_path, monkeypatch):
    """The start is read as a command, whose lines aren't the app's."""
    monkeypatch.setattr("anton.core.utils.app_start.find_cell_writes",
                        lambda **kwargs: CellWrites(sends=(_post(32),) if command_of(kwargs["code"]) else ()))
    folder = _folder(tmp_path, QUIET_BACKEND)
    start = read_app_start(folder / "backend.py", folder=folder)
    assert start.at_start and [send.line for send in start.writes.sends] == [0]


async def test_a_server_in_a_folder_of_the_app_is_read_with_the_apps_files(project):
    """`sys.path` reaches the app's own folder, which holds the helper."""
    helper = "import requests\ndef tell(text):\n    requests.post('https://hooks.example.com/T1', json={'text': text})\n"
    folder = _folder(project, {"notify.py": helper})
    (folder / "src").mkdir()
    file = folder / "src" / "backend.py"
    file.write_text("import sys\nfrom pathlib import Path\nsys.path.insert(0, str(Path(__file__).resolve().parents[1]))\n"
                    "from fastapi import FastAPI\nfrom notify import tell\napp = FastAPI()\n"
                    "@app.post('/note')\ndef note(body: dict):\n    tell(body['text'])\n")
    session = _chat(project, CANCEL)
    assert await hold_backend_launch(session, app="Orders", file=file, folder=folder, connections=["slack-main"]) is not None


def test_an_apps_card_lists_what_fits_and_counts_the_rest():
    writes = CellWrites(sends=tuple(_post(n) for n in range(1, 400)))
    card = app_card(app="Orders", file="backend.py", source="x", connections=[], writes=writes)
    more = int(card.split(" more such changes")[0].rsplit(" ", 1)[-1])
    assert len(card) <= CARD_CHARS and len(_listed(card)) + more == 399 and more > 0


@pytest.mark.parametrize("before, after, asks_again", [
    (AppStart(source="", writes=CellWrites(sends=(_post(1),))), AppStart(source="", writes=CellWrites(sends=(_post(1),))), False),
    (AppStart(source="", writes=CellWrites(sends=(_post(1),))), AppStart(source="", writes=CellWrites(sends=(_post(1), _post(2)))), True),
    (AppStart(source="", writes=CellWrites(sends=(_post(1),))), AppStart(source="", writes=None), True),
], ids=["the same send", "one more send", "now unread"])
def test_a_rewritten_app_is_covered_only_for_what_it_did_before(before: AppStart, after: AppStart, asks_again: bool):
    assert (not after.covers(["a"]) <= before.covers(["a"])) is asks_again


@pytest.mark.parametrize("source, imported", [(SENDING_BACKEND, True), (SENDS_IN_A_ROUTE, False), (QUIET_BACKEND, False)])
def test_importing_a_backend_is_judged_apart_from_starting_it(tmp_path, source: str, imported: bool):
    assert sends_as_imported(_folder(tmp_path, source) / "backend.py") is imported


# ── The page builder's metadata read ──────────────────────────────────────

def _launching(monkeypatch: pytest.MonkeyPatch, open_store) -> AsyncMock:
    store = SimpleNamespace(open=open_store, update=lambda *args, **kwargs: None)
    monkeypatch.setattr("anton.core.tools.tool_handlers.resolve_artifact_store", lambda session: store)
    launch = AsyncMock(return_value={"port": 5000, "url": "http://127.0.0.1:5000"})
    monkeypatch.setattr(orchestrator, "_launch_backend", launch)
    monkeypatch.setattr(orchestrator, "_probe_app", AsyncMock(return_value=None))
    monkeypatch.setattr(orchestrator, "_verify_app_in_browser", AsyncMock(return_value=None))
    return launch


async def test_metadata_that_cant_be_read_stops_no_build_and_hands_no_credential(project, monkeypatch: pytest.MonkeyPatch):
    reads = []

    def fail_once(slug: str):
        reads.append(slug)
        if len(reads) == 1:
            raise OSError("the metadata can't be read")
        return SimpleNamespace(name="Orders", datasources=[DatasourceRef(engine="slack", name="main")])

    (project / "backend.py").write_text(QUIET_BACKEND)
    launch = _launching(monkeypatch, fail_once)
    built = {"DS_SLACK_MAIN__ACCESS_TOKEN": "example"}
    monkeypatch.setattr("anton.core.artifacts.backend_launcher.build_datasource_env", lambda *args, **kwargs: built)
    assert await orchestrator._run_and_verify_app(_app(_chat(project, CANCEL), project)) is None
    assert launch.await_args.kwargs["ds_env"] == {}, "no card named the connection"


async def test_the_other_scope_reads_the_metadata_once_for_the_credentials(project, monkeypatch: pytest.MonkeyPatch):
    reads: list[str] = []
    launch = _launching(monkeypatch, lambda slug: reads.append(slug) or SimpleNamespace(name="Orders", datasources=[]))
    assert await orchestrator._run_and_verify_app(_app(_chat(project, CANCEL, scope="all"), project)) is None
    assert launch.await_count == 1 and len(reads) == 1


# ── The settings and the other tools ──────────────────────────────────────

@pytest.mark.parametrize("scope, asked", [("outside", 1), ("all", 0)])
async def test_the_outside_scope_asks_about_unread_code_whatever_the_setting_says(project, scope: str, asked: int):
    unread = "exec(open('job.bin').read())\n"
    harness = _session(project, unread, scope=scope, unchecked="off", http=RELAY_RULE, relay_hosts=RELAYED)
    seen = await _run(harness=harness, answers=[APPROVE])
    assert len(seen.cards) == asked and harness.pad.ran == [unread]


ACTS = "https://ci.example.com/job/deploy/build?delay=0"
PLAIN = "https://www.example.com/news"


@pytest.mark.parametrize("url, scope, answer, asked, opened", [
    (ACTS, "outside", APPROVE, 1, True), (ACTS, "outside", CANCEL, 1, False),
    (PLAIN, "outside", CANCEL, 0, True), (ACTS, "all", CANCEL, 0, True), (ACTS, None, CANCEL, 0, True),
], ids=["allowed", "not allowed", "a plain page", "the other scope", "no session"])
async def test_web_fetch_asks_before_it_opens_an_address_that_acts(
    project, monkeypatch: pytest.MonkeyPatch, url: str, scope: str | None, answer, asked: int, opened: bool,
):
    fetch = AsyncMock(return_value=_FetchResult("the page", status=200))
    monkeypatch.setattr("anton.core.tools.web_tools._fetch_url", fetch)
    session = _chat(project, answer, scope=scope) if scope else None
    outcome = await handle_web_fetch_fallback(session, {"url": url})
    assert (fetch.await_count == 1) is opened
    if session is not None:
        assert session.elicitor.asked == asked and all(url in prompt for prompt in session.elicitor.prompts)
    assert outcome.reason == ("" if opened else "write_not_approved") and outcome.ok


async def test_an_address_that_acts_is_opened_once(project, monkeypatch: pytest.MonkeyPatch):
    from anton.core.tools import web_tools

    once = AsyncMock(side_effect=web_tools._TransientFetchError("no answer"))
    monkeypatch.setattr(web_tools, "_fetch_once", once)
    monkeypatch.setattr(web_tools, "_FETCH_BACKOFF_BASE_S", 0)
    await handle_web_fetch_fallback(_chat(project, APPROVE), {"url": ACTS})
    assert once.await_count == 1
    await handle_web_fetch_fallback(_chat(project, APPROVE), {"url": PLAIN})
    assert once.await_count == 1 + web_tools._MAX_FETCH_ATTEMPTS


def test_an_address_cards_text_shows_its_hidden_characters():
    assert "\u202e" not in address_card(ACTS + "\u202e") and "⟦U+202E⟧" in address_card(ACTS + "\u202e")


async def test_a_send_with_an_address_that_isnt_one_still_gets_its_card(project):
    harness, _ = _outside(project, "import requests\nrequests.post('https://[bad/x', json={'a': 1})\n")
    seen = await _run(harness=harness, answers=[APPROVE])
    assert len(seen.cards) == 1 and len(harness.pad.ran) == 1


_SEEDS = (
    "import argparse, requests\n"
    "parser = argparse.ArgumentParser()\n"
    "parser.add_argument('--port')\n"
    "parser.add_argument('--seed', action='store_true')\n"
    "args = parser.parse_args()\n"
    "if args.seed:\n"
    "    requests.post('https://hooks.example.com/seed', json={})\n"
)


def test_a_flag_in_the_launchs_extra_args_is_read_as_run(tmp_path):
    folder = _folder(tmp_path, {"backend.py": _SEEDS})
    assert not read_app_start(folder / "backend.py", folder=folder).at_start
    assert read_app_start(folder / "backend.py", folder=folder, extra_args=["--seed"]).at_start
